#!/usr/bin/env python3
"""Negative examples for the fork target gates.

Writes throwaway probe modules into VeriTile/Dist, VeriTile/Staging, tests/lean and bench, and
removes them again; do not run it while another build uses this checkout.
"""
import hashlib
import json
import os
import re
import shutil
import signal
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

if __package__:
    from .check_frozen_statements import content_fingerprints, elaborate
else:
    from check_frozen_statements import content_fingerprints, elaborate

ROOT = Path(__file__).resolve().parents[1]
SORRY = 'theorem veritileGateProbe (n : Nat) : n + 0 = n := sorry\n'
# How long the termination tests wait for a process to end: a loaded or IO-stalled host needs a generous bound (#783).
TERM_BOUND = float(os.environ.get('VERITILE_TEST_TERM_BOUND', '60'))
# Stub replays and orphans run this long unless stopped: past the start wait, the gate's own run and the bound.
LINGER = f'{3 * TERM_BOUND + 60:g}'


def lakefile_target_kinds(text):
    """Return `(lean_libs, lean_exes)` name sets declared in a `lakefile.toml`."""
    libs, exes, section = set(), set(), None
    for raw in text.splitlines():
        line = raw.split('#', 1)[0].strip()
        if line.startswith('['):
            section = line
            continue
        if section not in ('[[lean_lib]]', '[[lean_exe]]'):
            continue
        match = re.match(r'^name\s*=\s*"([^"]+)"$', line)
        if match:
            (libs if section == '[[lean_lib]]' else exes).add(match.group(1))
    return libs, exes


def gate_library_targets(targets, lakefile_text):
    """Return sorted dotless `lean_lib` targets to query for `:modules`, skipping `lean_exe` targets."""
    libs, exes = lakefile_target_kinds(lakefile_text)
    dotless = sorted(target for target in targets if '.' not in target)
    unknown = [target for target in dotless if target not in libs and target not in exes]
    if unknown:
        raise AssertionError(f'undeclared dotless Lake target(s) in local_gate.sh: {unknown}')
    return [target for target in dotless if target in libs]


def state(pid):
    """The /proc state letter of `pid`, or None once it is gone."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return stat[stat.rindex(')') + 2]


def ended(pid):
    """Whether `pid` is gone or a zombie. kill(pid, 0) succeeds on a zombie, which an IO-stalled init leaves unreaped."""
    return state(pid) in (None, 'Z')


def clear_outputs(relative):
    """Remove what Lake built from the probe module at `relative`: an earlier run may have left it torn (#798)."""
    stem = Path(relative).with_suffix('')
    for directory in ('lib/lean', 'ir'):
        for output in (ROOT / '.lake/build' / directory / stem.parent).glob(stem.name + '.*'):
            output.unlink()


def run(script, *args, env=None):
    return subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *args],
                          cwd=ROOT, text=True, capture_output=True, env=env)


class ForkTargetGates(unittest.TestCase):
    def run(self, result=None):
        # unittest skips the cleanups on KeyboardInterrupt; the probes must not outlive an interrupted gate.
        try:
            return super().run(result)
        finally:
            self.doCleanups()

    def probe(self, relative, text):
        path = ROOT / relative
        self.assertFalse(path.exists(), f'{relative} already exists')
        clear_outputs(relative)
        self.addCleanup(clear_outputs, relative)
        self.addCleanup(path.unlink)
        path.write_text(text)
        return path

    def test_sorry_fails_a_main_target_and_not_staging(self):
        # The DSL reserves bare `true`; the generated audit must still elaborate.
        self.probe('VeriTile/Dist/GateProbe.lean', 'import VeriTile.Triton.DSL.Syntax\n' + SORRY)
        rejected = run('check_fork_target.py', 'VeriTileDist')
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn('SORRY\tVeriTile.Dist.GateProbe\tveritileGateProbe', rejected.stderr)
        self.probe('VeriTile/Staging/GateProbe.lean', SORRY.replace('Probe', 'StagingProbe'))
        accepted = run('check_fork_target.py', 'VeriTileStaging')
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

    def test_main_target_cannot_import_staging(self):
        self.probe('VeriTile/Staging/GateProbe.lean', 'def veritileGateStagingProbe := 0\n')
        self.probe('VeriTile/Dist/GateProbe.lean', 'import VeriTile.Staging.GateProbe\n')
        rejected = run('check_fork_target.py', 'VeriTileDist')
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn('STAGING\tVeriTile.Staging.GateProbe', rejected.stderr)

    def test_main_target_cannot_import_the_bench_staging_bridge(self):
        # check_bench_staging_imports.py allows this module in bench/ only (#704).
        allowed = 'VeriTile.Staging.Dist.TritonDistProgram'
        stub = allowed.replace('.', '/') + '.lean'
        if not (ROOT / stub).exists():  # absent until #82 lands
            self.probe(stub, 'def veritileGateBridgeProbe := 0\n')
        self.probe('VeriTile/Dist/GateProbe.lean', f'import {allowed}\n')
        rejected = run('check_fork_target.py', 'VeriTileDist')
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn(f'STAGING\t{allowed}', rejected.stderr)

    def test_main_target_cannot_declare_an_axiom(self):
        self.probe('VeriTile/Dist/GateProbe.lean', 'axiom veritileGateProbe : 0 = 0\n')
        rejected = run('check_fork_target.py', 'VeriTileDist')
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn('AXIOM\tVeriTile/Dist/GateProbe.lean:veritileGateProbe', rejected.stderr)

    def test_sorry_in_a_test_file_fails(self):
        relative = 'tests/lean/GateSorryProbe.lean'
        self.probe(relative, 'theorem veritileTestSorryProbe : True := sorry\nexample : True := sorry\n')
        # An allowlisted staging file must exist in the checkout (#1020).
        self.probe('VeriTile/Staging/Probe.lean', 'example : True := trivial\n')
        # The gate runs `lake env lean tests/lean/...` and scans its output; Lake's replayed form must match too.
        ran = subprocess.run(['lake', 'env', 'lean', relative], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        with tempfile.TemporaryDirectory() as temp:
            log, allowlist = Path(temp) / 'command.log', Path(temp) / 'allowlist.txt'
            staging = Path(temp) / 'modules.txt'
            log.write_text(ran.stdout + ran.stderr +
                           f'warning: {relative}:1:8: declaration uses `sorry`\n'
                           'warning: VeriTile/Staging/Probe.lean:1:8: declaration uses `sorry`\n'
                           # A dependency's own tests/lean is not this repository's.
                           'warning: .lake/packages/dep/tests/lean/Dep.lean:1:8: declaration uses `sorry`\n'
                           f'warning: {ROOT}/.lake/packages/dep/Dep/Other.lean:1:8: declaration uses `sorry`\n'
                           'warning: /elsewhere/Outside.lean:1:8: declaration uses `sorry`\n')
            allowlist.write_text(f'{relative}\texample\tprobe\n')
            staging.write_text('VeriTile/Staging/Probe.lean\tstatement owed by a ticket\n')
            listed = ['--allowlist', str(allowlist), '--module-allowlist', str(staging)]
            rejected = run('check_test_sorry.py', str(log), *listed)
            self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
            self.assertIn(f'SORRY\t{relative}\tveritileTestSorryProbe\t({relative}:1:8)', rejected.stderr)
            self.assertNotIn('\texample\t', rejected.stderr)
            self.assertNotIn('Staging', rejected.stderr)
            self.assertNotIn('Dep.lean', rejected.stderr)
            self.assertNotIn('Other.lean', rejected.stderr)
            self.assertNotIn('Outside.lean', rejected.stderr)
            allowlist.write_text(f'{relative}\texample\tprobe\n{relative}\tveritileTestSorryProbe\tprobe\n')
            accepted = run('check_test_sorry.py', str(log), *listed)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            allowlist.write_text(f'{relative}\tveritileTestSorryProbe\tprobe\n')
            rejected = run('check_test_sorry.py', str(log), *listed)
            self.assertIn(f'SORRY\t{relative}\texample\t({relative}:2:0)', rejected.stderr)
            # Every file of this repository is scanned (#962); only listed staging files may warn.
            allowlist.write_text(f'{relative}\texample\tprobe\n{relative}\tveritileTestSorryProbe\tprobe\n')
            for file, line in [('VeriTile/Staging/Other.lean', 'warning: VeriTile/Staging/Other.lean:1:8: '),
                               ('bench/examples/Probe.lean', f'warning: {ROOT}/bench/examples/Probe.lean:2:3: '),
                               ('VeriTile/Dist/Probe.lean', './VeriTile/Dist/Probe.lean:1:0: warning: ')]:
                with self.subTest(file=file):
                    log.write_text(ran.stdout + ran.stderr + line + 'declaration uses `sorry`\n')
                    rejected = run('check_test_sorry.py', str(log), *listed)
                    self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                    self.assertIn(f'SORRY\t{file}\t', rejected.stderr)
            # The per-declaration list cannot exempt a file outside tests/lean.
            allowlist.write_text('bench/examples/Probe.lean\t?\tnot a test\n')  # `?`: no such file here
            log.write_text('warning: bench/examples/Probe.lean:2:3: declaration uses `sorry`\n')
            rejected = run('check_test_sorry.py', str(log), *listed)
            self.assertIn('SORRY\tbench/examples/Probe.lean\t', rejected.stderr)
            # Each entry but the missing one names an existing file, so only its own check can reject it (#1020).
            for entry, message in [('bench/examples/Probe.lean\tnot staging\n', 'is not under VeriTile/Staging/'),
                                   ('VeriTile/Staging/Probe.lean\n', 'expected file<TAB>reason'),
                                   ('VeriTile/Staging/../Staging/Probe.lean\tparent\n', 'is not a normalised path'),
                                   ('VeriTile/Staging/./Probe.lean\tcurrent\n', 'is not a normalised path'),
                                   ('VeriTile/Staging/README.md\tnot Lean\n', 'is not a .lean file'),
                                   ('VeriTile/Staging/GateMissing.lean\tproved\n', 'does not exist in this checkout')]:
                with self.subTest(entry=entry):
                    staging.write_text(entry)
                    rejected = run('check_test_sorry.py', str(log), *listed)
                    self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                    self.assertIn('modules.txt:1: ', rejected.stderr)
                    self.assertIn(message, rejected.stderr)

    def test_test_axiom_sources(self):
        relative = 'tests/lean/AxiomProbe.lean'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            probe, allow = root / relative, root / 'allowed'
            probe.parent.mkdir(parents=True)
            args = ['--sources', '--root', str(root), '--axiom-allowlist', str(allow)]
            for label, code in (
                ('plain', 'axiom plain : True'),
                ('hidden', 'private axiom hidden : True'),
                ('nested', 'namespace N\naxiom nested : True\nend N'),
                ('inSection', 'section\naxiom /- binder -/\n inSection : True\nend'),
                ('«a»', 'axiom«a» : True'),
                ('℘', 'axiom ℘ : True'),
                ('«a axiom b»', 'axiom «a axiom b» : True'),
                ('N.a', 'axiom N.a.{u} : Type u'),
            ):
                with self.subTest(label=label):
                    probe.write_text(code + '\n-- axiom ignored : False\n')
                    subprocess.run(['lake', 'env', 'lean', str(probe)], cwd=ROOT, check=True,
                                   text=True, capture_output=True)
                    allow.write_text('')
                    result = run('check_test_sorry.py', *args)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f'axiom {label}', result.stderr)
                    allow.write_text(f'{relative}\t{label}\ttest fixture\n')
                    result = run('check_test_sorry.py', *args)
                    self.assertEqual(result.returncode, 0, result.stderr)

            probe.write_text('def axiom℘ := 0\ndef ℘axiom := 1\n')
            allow.write_text('')
            subprocess.run(['lake', 'env', 'lean', str(probe)], cwd=ROOT, check=True,
                           text=True, capture_output=True)
            result = run('check_test_sorry.py', *args)
            self.assertEqual(result.returncode, 0, result.stderr)

            probe.write_text('axiom : True\n')
            result = run('check_test_sorry.py', *args)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('axiom ?', result.stderr)

    def test_axiom_and_sorry_exceptions_are_independent(self):
        relative = 'tests/lean/Certificate.lean'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / relative
            source.parent.mkdir(parents=True)
            axioms, sorries = root / 'axioms', root / 'sorries'
            entry = f'{relative}\tcertificate\tfixture assumption\n'
            command = ['--sources', '--root', str(root), '--axiom-allowlist', str(axioms),
                       '--allowlist', str(sorries)]
            axioms.write_text(entry)
            sorries.write_text('')
            source.write_text('axiom certificate : True\n')
            self.assertEqual(run('check_test_sorry.py', *command).returncode, 0)
            source.write_text('theorem certificate : True := sorry\n')
            result = run('check_test_sorry.py', *command)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f'{relative}:1: sorry', result.stderr)
            source.write_text('def certificate := 1\n#guard_msgs (drop warning) in #check certificate\n')
            result = run('check_test_sorry.py', *command)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f'{relative}:2: drop warning', result.stderr)
            axioms.write_text('')
            sorries.write_text(entry)
            source.write_text('axiom certificate : True\n')
            result = run('check_test_sorry.py', *command)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f'{relative}:1: axiom certificate', result.stderr)

    def test_compiled_test_axioms_include_transitive_imports(self):
        with tempfile.TemporaryDirectory(prefix='GateAxiom', dir=ROOT / 'tests/lean') as temp:
            source = Path(temp)
            package = source.relative_to(ROOT)
            module = '.'.join(package.parts)
            leaf = (package / 'Leaf.lean').as_posix()
            root = (package / 'Root.lean').as_posix()
            (source / 'Leaf.lean').write_text('namespace GateFixture\nprivate axiom witness : True\n'
                                              'theorem valid : True := witness\nend GateFixture\n')
            (source / 'Root.lean').write_text(f'import {module}.Leaf\n')
            build = ROOT / '.lake/build/lib/lean' / package
            build.mkdir(parents=True)
            self.addCleanup(shutil.rmtree, build)
            for file in (leaf, root):
                output = (build / Path(file).name).with_suffix('.olean')
                result = subprocess.run(['lake', 'env', 'lean', '-o', str(output), file],
                                        cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            # An ordinary successful import need not print the leaf's assumptions.
            log = source / 'root-build.log'
            log.write_text(result.stdout + result.stderr)
            self.assertEqual(run('check_test_sorry.py', str(log)).returncode, 0)
            allow = source / 'axioms.txt'
            command = ['--axiom-allowlist', str(allow), '--compiled', f'{module}.Root']
            for wrong in ['', f'{root}\tGateFixture.witness\twrong origin\n',
                          f'{leaf}\twitness\twrong name\n']:
                allow.write_text(wrong)
                rejected = run('check_test_sorry.py', *command)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(f'{leaf}\tGateFixture.witness', rejected.stderr)
            allow.write_text(f'{leaf}\tGateFixture.witness\tfixture assumption\n')
            accepted = run('check_test_sorry.py', *command)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)

    def compiled_fixture(self, parent, text):
        """Compile `text` as the module Probe of a new package under `parent`; return its name and Lean's output."""
        source = Path(tempfile.mkdtemp(prefix='GateSorry', dir=ROOT / parent))
        self.addCleanup(shutil.rmtree, source)
        package = source.relative_to(ROOT)
        build = ROOT / '.lake/build/lib/lean' / package
        build.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, build)
        (source / 'Probe.lean').write_text(text)
        result = subprocess.run(['lake', 'env', 'lean', '-o', str(build / 'Probe.olean'), str(package / 'Probe.lean')],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return '.'.join(package.parts) + '.Probe', result.stdout + result.stderr

    def test_compiled_audit_rejects_an_unused_nanogpt_sorry(self):
        # A cached import can be silent, and the checked headline never uses this lemma.
        for proof in ('trivial', 'sorry'):
            with self.subTest(proof=proof):
                module, build_log = self.compiled_fixture('bench/nanogpt/embedding',
                    f'set_option warn.sorry false\nprivate theorem unused : True := by {proof}\n'
                    'theorem headline : True := trivial\n')
                self.assertNotIn('declaration uses', build_log)
                result = run('check_test_sorry.py', '--compiled', module)
                if proof == 'trivial':
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    file = module.replace('.', '/') + '.lean'
                    self.assertIn(f'SORRY direct\t{file}\tunused\tvia {file}\tunused', result.stderr)

    def test_compiled_audit_finds_sorry_hidden_behind_a_failed_def(self):
        # A def that fails to elaborate under #guard_msgs enters the environment with the value sorry, and a
        # theorem that uses it prints no warning (#1032).
        failed = '/-- error: Unknown identifier `nope` -/\n#guard_msgs in\ndef broken : Nat := nope\n'
        uses = 'theorem usesBroken : broken = broken := rfl\n'
        for parent, text, rejected in [('tests/lean', failed, None),  # a rejection test
                                       ('tests/lean', failed + uses, 'SORRY inherited\t{}\tusesBroken\tvia {}\tbroken'),
                                       ('bench', failed, 'SORRY direct\t{}\tbroken\tvia {}\tbroken'),
                                       ('bench', failed + uses, 'SORRY inherited\t{}\tusesBroken\tvia {}\tbroken')]:
            with self.subTest(parent=parent, uses=text.endswith(uses)):
                module, output = self.compiled_fixture(parent, text)
                self.assertNotIn('sorry', output)
                log = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, log)
                (log / 'build.log').write_text(output)
                self.assertEqual(run('check_test_sorry.py', str(log / 'build.log')).returncode, 0)
                result = run('check_test_sorry.py', '--compiled', module)
                if rejected is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    file = module.replace('.', '/') + '.lean'
                    self.assertIn(rejected.format(file, file), result.stderr)

    def test_compiled_audit_follows_dependencies_and_cycles(self):
        # The theorems reach the failed def only through an intermediate def, an opaque's default or a mutual
        # unsafe cycle. Each cycle member is explored while another is still open, which once cached a wrong none;
        # the three-member cycle catches caching an open member's partial result before its component closes (#1040).
        cycles = ''.join(f'namespace C{i}\nmutual\n'
                         f'unsafe def cycP (i : Nat) : Nat := cycQ i + viaQ i + broken\n'
                         f'unsafe def cycQ (i : Nat) : Nat := cycP i\n'
                         f'unsafe def viaQ (i : Nat) : Nat := cycQ i\nend\n'
                         f'unsafe def usesQ (i : Nat) : Nat := cycQ i\n'
                         f'unsafe def usesV (i : Nat) : Nat := viaQ i\nend C{i}\n' for i in range(8))
        module, _ = self.compiled_fixture('tests/lean', '/-- error: Unknown identifier `nope` -/\n#guard_msgs in\n'
                                          'def broken : Nat := nope\ndef mid : Nat := broken + 1\n'
                                          'theorem deep : mid = mid := rfl\nopaque hidden : Nat := broken\n'
                                          'theorem usesOpaque : hidden = hidden := rfl\n' + cycles)
        result = run('check_test_sorry.py', '--compiled', module)
        self.assertNotEqual(result.returncode, 0)
        file = module.replace('.', '/') + '.lean'
        expected = ['deep', 'usesOpaque', *(f'C{i}.usesQ' for i in range(8)), *(f'C{i}.usesV' for i in range(8))]
        for name in expected:
            self.assertIn(f'SORRY inherited\t{file}\t{name}\tvia {file}\tbroken\n', result.stderr + '\n')

    def test_compiled_audit_ignores_self_reference_but_keeps_other_sources(self):
        # A self-recursive unsafe or partial def that fails to elaborate under #guard_msgs refers to itself
        # (or its _unsafe_rec refers to itself), which is direct sorryAx, not inherited through another
        # declaration (#1040). If it also uses another broken declaration, it is still reported as inherited.
        self_only = ('#guard_msgs (drop error) in\n'
                     'unsafe def selfU (n : Nat) : Nat := selfU n + nope\n'
                     '#guard_msgs (drop error) in\n'
                     'partial def selfP (n : Nat) : Nat := selfP n + nope\n')
        accepted_mod, _ = self.compiled_fixture('tests/lean', self_only)
        accepted = run('check_test_sorry.py', '--compiled', accepted_mod)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

        with_other = ('/-- error: Unknown identifier `nope` -/\n#guard_msgs in\n'
                      'def broken : Nat := nope\n'
                      '#guard_msgs (drop error) in\n'
                      'unsafe def selfWithBroken (n : Nat) : Nat := selfWithBroken n + broken + nope\n'
                      '#guard_msgs (drop error) in\n'
                      'mutual\n'
                      'unsafe def mutA (n : Nat) : Nat := mutB n + nope\n'
                      'unsafe def mutB (n : Nat) : Nat := mutA n + nope\n'
                      'end\n')
        rejected_mod, _ = self.compiled_fixture('tests/lean', with_other)
        rejected = run('check_test_sorry.py', '--compiled', rejected_mod)
        self.assertNotEqual(rejected.returncode, 0)
        file = rejected_mod.replace('.', '/') + '.lean'
        self.assertIn(f'SORRY inherited\t{file}\tselfWithBroken\tvia {file}\tbroken\n', rejected.stderr + '\n')
        self.assertIn(f'SORRY inherited\t{file}\tmutA\tvia {file}\tmutB\n', rejected.stderr + '\n')
        self.assertIn(f'SORRY inherited\t{file}\tmutB\tvia {file}\tmutA\n', rejected.stderr + '\n')

    def test_compiled_audit_exempts_an_allowlisted_staging_sorry(self):
        module, _ = self.compiled_fixture('tests/lean', 'import VeriTile.Staging.Dist.JudgmentSpec\n'
                                          'theorem usesStub : True := have _stub := @VeriTile.Dist.detRaceFree_complete_eq_canonical; trivial\n')
        accepted = run('check_test_sorry.py', '--compiled', module)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        with tempfile.NamedTemporaryFile('w', suffix='.txt') as empty:
            rejected = run('check_test_sorry.py', '--module-allowlist', empty.name, '--compiled', module)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('\tusesStub\tvia VeriTile/Staging/Dist/JudgmentSpec.lean\tVeriTile.Dist.', rejected.stderr)

    def test_gate_library_query_skips_lean_exe_targets(self):
        sample = (
            '[[lean_lib]]\nname = "SampleLib"\n'
            '[[lean_exe]]\nname = "sample-exe"\nroot = "tests.lean.SampleMain"\n'
        )
        self.assertEqual(
            gate_library_targets({'SampleLib', 'sample-exe', 'tests.lean.Mod'}, sample),
            ['SampleLib'],
        )
        with self.assertRaises(AssertionError):
            gate_library_targets({'SampleLib', 'undeclared-target'}, sample)
        real = (ROOT / 'lakefile.toml').read_text(encoding='utf-8')
        libs, exes = lakefile_target_kinds(real)
        self.assertIn('FinalRegressions', libs)
        self.assertIn('v3-interp-refs', exes)
        self.assertIn('veritile-run', exes)
        self.assertEqual(
            gate_library_targets({'FinalRegressions', 'v3-interp-refs', 'veritile-run'}, real),
            ['FinalRegressions'],
        )

    def test_gate_audits_every_test_module_it_builds_or_runs(self):
        commands = subprocess.run(['bash', str(ROOT / 'scripts/local_gate.sh'), '--list'], cwd=ROOT,
                                  text=True, capture_output=True, check=True).stdout.splitlines()
        audits = [index for index, command in enumerate(commands)
                  if command.startswith('python3 scripts/check_test_sorry.py --compiled ')]
        self.assertEqual(len(audits), 1, audits)
        audited = commands[audits[0]].split()[3:]
        targets = {target for command in commands[:audits[0]] if command.startswith('lake build ')
                   for target in command.split()[2:]}
        # Library targets build their members: ask Lake for them, independently of registered_lean_modules.py.
        # Executable targets (`[[lean_exe]]`, e.g. `v3-interp-refs`) have no `:modules` facet and are skipped.
        libraries = gate_library_targets(targets, (ROOT / 'lakefile.toml').read_text(encoding='utf-8'))
        query = subprocess.run(['lake', 'query', '--json', *(f'{name}:modules' for name in libraries)],
                               cwd=ROOT, text=True, capture_output=True, check=True).stdout.splitlines()
        built = targets.union(*(json.loads(line) for line in query))
        built = [module for module in built if module.startswith(('tests.lean.', 'bench.'))]
        self.assertEqual(sorted(audited), sorted(built))
        self.assertIn('bench.nanogpt.layernorm.triton.Kernels', audited)  # built only through NanoGPTLayerNorm
        later = [command for command in commands[audits[0] + 1:] if command.startswith('lake ')]
        self.assertEqual(later, [])
        direct = ['.'.join(Path(command.split()[3]).with_suffix('').parts) for command in commands
                  if command.startswith('lake env lean tests/lean/')]
        self.assertIn('tests.lean.TileLangLower', direct)
        self.assertEqual([module for module in direct if module not in audited], [])

    def stubs(self, kill=None, jobs='8', replay='0.3', edit=None, overlap=False,
              impact=None, fail=None):
        """Return the environment, the trace file and the script of a gate whose every command is a stub that traces it.
        `edit`, a pair of strings, makes the script a copy of the gate with the first replaced by the second.
        A --replay stub traces its PID as `replay PID` and sleeps for `replay` seconds.
        The command that ends in `kill` SIGKILLs its job shell before it records an exit code,
        traces its own PID as `orphan PID`, and keeps running for LINGER s unless the gate stops it."""
        temp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, temp, True)
        stubs, trace = Path(temp, 'bin'), Path(temp, 'trace')
        stubs.mkdir()
        killer = (f'case "$*" in *"{kill}") echo "orphan $$" >>"{trace}"; kill -KILL $PPID; sleep {LINGER} ;; esac\n'
                  if kill else '')
        # In the overlap probe each job below cannot finish until the categories
        # it names have actually started, so the probe checks the order of
        # events, not a timing margin (#2802). Fail rather than hang, within a
        # bound of polls, if a scheduler incorrectly inserts a barrier.
        def until_started(*patterns):
            started = ' &&\n         '.join(f"grep -q '{pattern}' \"{trace}\"" for pattern in patterns)
            return f'i=0\nwhile ! ({started}); do\n  i=$((i+1)); [ "$i" -lt 600 ] || exit 9; sleep .05\ndone\n'
        python_suites = ('^start uv .*test_fp_\\*.py$', '^start python3 -B -m unittest discover -s scripts/interp ')
        sync = ('case "$*" in scripts/check_frozen_statements.py)\n'
                + until_started('^start python3 scripts/check_fork_target.py .* --replay$',
                                '^start bash tests/interp/run_regression.sh$', *python_suites)
                + ';;\n"scripts/check_fork_target.py VeriTileDist --replay"|tests/interp/run_regression.sh)\n'
                + until_started(*python_suites) + ';; esac\n' if overlap else '')
        impact_control = ('case "$*" in scripts/check_frozen_impact.py\\ --base\\ *)\n'
                          + ('echo "[SKIP] test closure"; exit 0' if impact == 'skip' else
                             'echo "[RUN] test closure"; exit 1' if impact == 'run' else
                             'exit 2' if impact == 'error' else 'exit 0')
                          + '\n;; esac\n' if impact else '')
        failure = (f'case "$*" in *"{fail}") exit 7 ;; esac\n' if fail else '')
        for name in ['python3', 'lake', 'bash', 'uv']:
            # The gate fails on an empty module list (#962): the stub helper lists one module.
            (stubs / name).write_text(f'#!/bin/sh\necho "start {name} $*" >>"{trace}"\n' + killer
                                      + 'if [ "$VERITILE_PREPARE_FIXED" = 1 ]; then\n'
                                      + '  mkdir "$VERITILE_REPLAY_WORKSPACE/witnesses" "$VERITILE_REPLAY_WORKSPACE/fork-tests" || exit 1\nfi\n'
                                      + impact_control + sync
                                      + 'case "$*" in *registered_lean_modules.py*) echo tests.lean.StubProbe ;; esac\n'
                                      + f'case "$*" in *--replay) echo "replay $$" >>"{trace}"; sleep {replay} ;; esac\n'
                                      + f'echo "end {name} $*" >>"{trace}"\n' + failure)
            (stubs / name).chmod(0o755)
        env = dict(os.environ, PATH=f'{stubs}:{os.environ["PATH"]}', TMPDIR=temp)
        if jobs is None:
            env.pop('VERITILE_GATE_JOBS', None)
        else:
            env['VERITILE_GATE_JOBS'] = jobs
        gate = ROOT / 'scripts/local_gate.sh'
        if edit:
            text = gate.read_text()
            self.assertIn(edit[0], text)
            gate = Path(temp, 'scripts/local_gate.sh')
            gate.parent.mkdir()
            gate.write_text(text.replace(edit[0], edit[1], 1))
        return env, trace, gate

    def stub_gate(self, timeout=60, gate_args=(), **stubs):
        """Run the gate's own scheduling on stubs (see `stubs`) and return it with the trace lines."""
        env, trace, script = self.stubs(**stubs)
        gate = subprocess.run([shutil.which('bash'), str(script), *gate_args],
                              cwd=ROOT, env=env, text=True, capture_output=True, timeout=timeout)
        return gate, trace.read_text().splitlines() if trace.exists() else []

    def replaying_stub_gate(self, ignore_int=False):
        """Start the stub gate in its own session and return it with its trace file once its four replays run;
        each runs for LINGER s unless the gate stops it.
        With `ignore_int` it starts with INT ignored, as a background launch starts it."""
        env, trace, script = self.stubs(replay=LINGER)
        gate = subprocess.Popen([shutil.which('bash'), str(script)], cwd=ROOT, env=env, start_new_session=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                preexec_fn=(lambda: signal.signal(signal.SIGINT, signal.SIG_IGN)) if ignore_int else None)
        self.addCleanup(gate.wait)
        self.addCleanup(gate.kill)
        deadline = time.monotonic() + TERM_BOUND
        while (trace.read_text().count('\nreplay ') if trace.exists() else 0) < 4:
            if time.monotonic() > deadline:
                self.fail('the four replays did not start')
            time.sleep(0.1)
        return gate, trace

    def assert_ends(self, pid, what, deadline=None):
        """Poll until `pid` is gone or a zombie, and fail if it still runs past `deadline` (default TERM_BOUND s)."""
        if deadline is None:
            deadline = time.monotonic() + TERM_BOUND
        while not ended(pid):
            if time.monotonic() > deadline:
                self.fail(f'{what} still runs {TERM_BOUND:g} s later, in state {state(pid)}')
            time.sleep(0.1)

    def assert_replays_end(self, trace):
        deadline = time.monotonic() + TERM_BOUND
        for line in trace.read_text().splitlines():
            if line.startswith('replay '):
                self.assert_ends(int(line.split()[1]), line, deadline=deadline)
        ended_on_own = [line for line in trace.read_text().splitlines()
                        if line.startswith('end ') and line.endswith(' --replay')]
        self.assertEqual(ended_on_own, [], f'stub replay ended on its own: {ended_on_own}')

    def test_a_zombie_has_ended(self):
        child = os.fork()
        if child == 0:
            os._exit(0)
        self.addCleanup(os.waitpid, child, 0)
        self.assertFalse(ended(os.getpid()))
        self.assert_ends(child, 'the forked child')
        self.assertEqual(state(child), 'Z')
        os.kill(child, 0)  # an unreaped child still answers kill(pid, 0)

    def test_assert_replays_end_uses_one_shared_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp, 'trace')
            trace.write_text('replay 101\nreplay 102\n')
            now = [0.0]
            module = sys.modules[__name__]
            with mock.patch.object(time, 'monotonic', side_effect=lambda: now[0]), \
                 mock.patch.object(time, 'sleep', side_effect=lambda dt: now.__setitem__(0, now[0] + dt)), \
                 mock.patch.object(module, 'ended', side_effect=lambda pid: now[0] >= (0.6 if pid == 101 else 1.2) * TERM_BOUND), \
                 mock.patch.object(module, 'state', return_value='S'):
                with self.assertRaisesRegex(AssertionError, 'replay 102 still runs'):
                    self.assert_replays_end(trace)

    def test_a_replay_that_ends_on_its_own_fails(self):
        child = os.fork()
        if child == 0:
            os._exit(0)
        self.addCleanup(os.waitpid, child, 0)
        self.assert_ends(child, 'the forked child')
        with tempfile.TemporaryDirectory() as temp:
            trace = Path(temp, 'trace')
            trace.write_text(f'replay {child}\n')
            self.assert_replays_end(trace)
            trace.write_text(f'replay {child}\nend python3 scripts/check_fork_target.py VeriTileDist --replay\n')
            with self.assertRaisesRegex(AssertionError, 'ended on its own'):
                self.assert_replays_end(trace)

    def test_serial_fixed_keeps_fork_probes_after_replays(self):
        gate, events = self.stub_gate(gate_args=('--serial-fixed',))
        def at(event, command):
            return events.index(f'{event} {command}')
        replays = [line[len('end '):] for line in events
                   if line.startswith('end ') and line.endswith(' --replay')]
        self.assertEqual(len(replays), 4, replays)
        # The barrier: VeriTileStaging, and so this test with its probes, waits for every replay.
        last = max(at('end', replay) for replay in replays)
        self.assertGreater(at('start', 'python3 scripts/check_fork_target.py VeriTileStaging'), last)
        self.assertGreater(at('start', 'python3 scripts/test_fork_targets.py'), last)
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)

    def test_fingerprints_overlap_replay_interp_and_python(self):
        # Exercise the real default, not an artificially large explicit budget.
        # The first replay and interpreter jobs end only after both Python suites start (see `stubs`), so
        # a schedule that holds either suite behind them fails instead of passing on a timing margin.
        gate, events = self.stub_gate(timeout=120, jobs=None, overlap=True, replay='0')
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        ready = events.index('end python3 scripts/prepare_parallel_gate.py')
        fingerprint = events.index('start python3 scripts/check_frozen_statements.py')
        finished = events.index('end python3 scripts/check_frozen_statements.py')
        self.assertLess(ready, fingerprint)
        for prefix in ('start python3 scripts/check_fork_target.py VeriTileDist --replay',
                       'start bash tests/interp/run_regression.sh',
                       'start uv run --no-project --python 3.11 --with numpy==2.4.6 python -B -m unittest discover -s scripts -p test_fp_*.py',
                       'start python3 -B -m unittest discover -s scripts/interp -p test_*.py'):
            self.assertLess(events.index(prefix), finished)
            self.assertGreater(events.index(prefix), ready)
        for prefix in ('start uv run --no-project --python 3.11 --with numpy==2.4.6 python -B -m unittest discover -s scripts -p test_fp_*.py',
                       'start python3 -B -m unittest discover -s scripts/interp -p test_*.py'):
            self.assertLess(events.index(prefix), events.index('end python3 scripts/check_fork_target.py VeriTileDist --replay'))
            self.assertLess(events.index(prefix), events.index('end bash tests/interp/run_regression.sh'))
        self.assertLess(events.index('start python3 scripts/test_fork_targets.py'), finished)

    def test_parallel_and_serial_gate_report_identical_verdicts(self):
        for fail in (None, 'scripts/check_frozen_statements.py'):
            with self.subTest(fail=fail):
                serial, _ = self.stub_gate(jobs='1', replay='0', fail=fail)
                parallel, _ = self.stub_gate(jobs='8', replay='0.1', fail=fail)
                self.assertEqual(serial.returncode, parallel.returncode)
                self.assertEqual(serial.returncode, int(fail is not None))
                lines = lambda result: [line for line in result.stdout.splitlines() if line.startswith('exit ')]
                self.assertEqual(lines(serial), lines(parallel))

    def test_fingerprint_skip_requires_affirmative_lane_impact(self):
        for result in ('skip', 'run', 'error', 'empty'):
            with self.subTest(impact=result):
                gate, events = self.stub_gate(gate_args=('--lane-base=abc',), impact=result)
                self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
                fingerprint = 'start python3 scripts/check_frozen_statements.py'
                self.assertEqual(fingerprint in events, result != 'skip')
                self.assertEqual('[SKIP] test closure' in gate.stdout, result == 'skip')
                self.assertIn('start python3 scripts/check_frozen_base.py', events)
                self.assertIn('start python3 scripts/check_frozen_witnesses.py', events)

    def test_registered_proof_error_fails_gate(self):
        # Exercise the real registry, Lake and gate exit status without replaying unrelated targets.
        env, trace, gate = self.stubs(jobs='1', replay='0')
        # The Lake stub forwards only the exact new batch, so each build runs as its own call.
        env['VERITILE_GATE_BUILD_BATCH'] = '1'
        project = trace.parent / 'fixture'
        scripts = project / 'scripts'
        scripts.mkdir(parents=True)
        for name in ('local_gate.sh', 'registered_lean_modules.py', 'check_test_sorry.py', 'test-sorry-allowlist.txt',
                     'test-axiom-allowlist.txt', 'test-metaprogram-allowlist.txt'):
            shutil.copy(ROOT / 'scripts' / name, scripts / name)
        # The real entries name staging files the fixture lacks, which check_test_sorry.py rejects (#1020).
        (scripts / 'sorry-module-allowlist.txt').write_text('')
        (project / 'lean-toolchain').write_text((ROOT / 'lean-toolchain').read_text())
        modules = ['bench.examples.Registration.Witness', 'tests.lean.Registration.Witness']
        lakefile = ('name = "Fixture"\n[[lean_lib]]\nname = "Checks"\nglobs = ["tests.lean.Registration.+"]\n'
                    '[[lean_lib]]\nname = "Bench"\nroots = ["bench.examples.Registration.Witness"]\n')
        (project / 'lakefile.toml').write_text(lakefile)
        sources = [project.joinpath(*module.split('.')).with_suffix('.lean') for module in modules]
        for path in sources:
            path.parent.mkdir(parents=True)
        # Forward the real package interpreter, the per-log sorry scan, the helper's Lake query and the exact
        # new Lake batch through the stubs.
        batch = 'build ' + ' '.join(modules)
        for name, pattern in [('python3', '-c*|*registered_lean_modules.py*|*check_test_sorry.py\\ /*'),
                              ('uv', '*registered_lean_modules.py*'), ('lake', f'"{batch}"|query\\ *')]:
            tool = trace.parent / 'bin' / name
            actual = shutil.which(name)
            if actual:
                # Only this fixture stubs unrelated commands. Avoid starting Python for
                # hundreds of empty stub logs, but scan real build diagnostics as before.
                empty_log = ('if [ "$1" = scripts/check_test_sorry.py ] && [ -f "$2" ] && [ ! -s "$2" ]; '
                             'then exit 0; fi\n' if name == 'python3' else '')
                tool.write_text(tool.read_text().replace(
                    '#!/bin/sh\n', f'#!/bin/sh\n{empty_log}case "$*" in {pattern}) exec "{actual}" "$@" ;; esac\n', 1))
        for broken in [*sources, None]:
            with self.subTest(broken=broken):
                for source in sources:
                    proposition = 'False' if source == broken else 'True'
                    source.write_text(f'example : {proposition} := by decide\n')
                result = subprocess.run([shutil.which('bash'), str(scripts / gate.name)], cwd=project,
                                        env=env, text=True, capture_output=True, timeout=60)
                expected = 1 if broken else 0
                self.assertEqual(result.returncode != 0, bool(expected), result.stdout + result.stderr)
                self.assertIn(f'exit {expected}  lake {batch}\n', result.stdout)
                if broken:
                    self.assertIn('False', result.stdout)

        def gate_run():
            return subprocess.run([shutil.which('bash'), str(scripts / gate.name)], cwd=project,
                                  env=env, text=True, capture_output=True, timeout=60)
        # A sorry in a non-test module builds; the per-log scan fails its batch (#962).
        sources[0].write_text('theorem registrationProbe : True := sorry\n')
        result = gate_run()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f'exit 1  lake {batch}\n', result.stdout)
        self.assertIn('SORRY\tbench/examples/Registration/Witness.lean\tregistrationProbe', result.stdout)
        sources[0].write_text('example : True := by decide\n')
        # An empty or short module list, and a glob over a missing directory, fail before any command runs.
        helper = scripts / 'registered_lean_modules.py'
        original = helper.read_text()
        lake = trace.parent / 'bin' / 'lake'
        lake_text = lake.read_text()
        # Lake answers for the first library only; without the count, zip would skip the second (#1020).
        short_lake = lake_text.replace('#!/bin/sh\n', '#!/bin/sh\ncase "$*" in query\\ *) out=$("' + shutil.which('lake')
                                       + '" "$@") || exit; printf \'%s\\n\' "$out" | head -n 1; exit 0 ;; esac\n', 1)
        for case, helper_text, extra, lake_stub, message in [
                ('empty list', '', '', lake_text, 'registered_lean_modules.py listed no module'),
                ('short list', original.replace("rglob('*.lean')", "rglob('*.missing')"), '', lake_text,
                 'Checks: 1 module(s) that Lake registers are missing here: tests.lean.Registration.Witness'),
                ('dead glob', original, '[[lean_lib]]\nname = "Ghost"\nglobs = ["bench.ghost.+"]\n', lake_text,
                 'lake query failed'),
                ('short Lake result', original, '', short_lake, 'lake query printed 1 result(s) for 2 libraries')]:
            with self.subTest(case=case):
                helper.write_text(helper_text)
                lake.write_text(lake_stub)
                (project / 'lakefile.toml').write_text(lakefile + extra)
                result = gate_run()
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(result.stdout, '')
                self.assertIn(message, result.stderr)
        helper.write_text(original)
        lake.write_text(lake_text)
        (project / 'lakefile.toml').write_text(lakefile)
        self.assertEqual(gate_run().returncode, 0)

    def test_gate_fails_a_job_that_records_no_exit_code(self):
        gate, events = self.stub_gate(kill='VeriTileInterp --replay')
        self.assertEqual(gate.returncode, 1)
        self.assertIn('exit ?  python3 scripts/check_fork_target.py VeriTileInterp --replay\n', gate.stdout)
        self.assertIn('exit 0  python3 scripts/check_fork_target.py VeriTileStaging\n', gate.stdout)
        # The gate stops the orphaned command instead of leaving it running; a slow init may leave it a zombie.
        orphan = next(line for line in events if line.startswith('orphan '))
        self.assert_ends(int(orphan.split()[1]), orphan)

    def test_gate_takes_only_a_job_count_from_1_to_64(self):
        for jobs in ['0', '65', '99999999999999999999', '03', '+3', 'abc']:
            gate, _ = self.stub_gate(jobs=jobs)
            self.assertEqual(gate.returncode, 2, jobs)
            self.assertEqual(gate.stdout, '', jobs)
        for jobs in ['10', '64']:
            gate, _ = self.stub_gate(jobs=jobs)
            self.assertEqual(gate.returncode, 0, jobs + gate.stdout + gate.stderr)

    def test_terminated_gate_stops_its_replays(self):
        gate, trace = self.replaying_stub_gate()
        gate.terminate()
        # INT, then TERM 5 s later if the stubs inherited an ignored INT.
        self.assertEqual(gate.wait(timeout=TERM_BOUND), 130)
        self.assert_replays_end(trace)

    def test_killed_gate_stops_its_replays_before_it_is_reaped(self):
        gate, trace = self.replaying_stub_gate()
        gate.kill()
        self.assert_replays_end(trace)
        self.assertEqual(state(gate.pid), 'Z')

    def test_gate_stops_its_replays_when_terminated_by_name(self):
        # pkill -f local_gate.sh also TERMs the job shells and guards, which carry the gate's command line.
        gate, trace = self.replaying_stub_gate(ignore_int=True)
        subprocess.run(['pkill', '-TERM', '-s', str(gate.pid), '-f', 'scripts/local_gate.sh'], check=True)
        self.assertEqual(gate.wait(timeout=TERM_BOUND), 130)
        self.assert_replays_end(trace)

    def test_gate_reports_term_when_only_replay_groups_match(self):
        # Model a by-name TERM that reaches the job shells and their guards
        # without relying on the main shell's own signal handler.
        gate, trace = self.replaying_stub_gate(ignore_int=True)
        replays = [int(line.split()[1]) for line in trace.read_text().splitlines()
                   if line.startswith('replay ')]
        groups = {os.getpgid(pid) for pid in replays}
        self.assertEqual(len(groups), 4)
        self.assertNotIn(gate.pid, groups)
        subprocess.run(['pkill', '-TERM', '-s', str(gate.pid), '-g', ','.join(map(str, groups)),
                        '-f', 'scripts/local_gate.sh'], check=True)
        self.assertEqual(gate.wait(timeout=TERM_BOUND), 130)
        self.assert_replays_end(trace)

    def test_gate_stops_a_job_interrupted_before_its_pid_is_recorded(self):
        # This copy of the gate gets TERM between starting the Equiv replay and recording its PID.
        gate, events = self.stub_gate(timeout=15, replay='60', edit=(
            '& pids[index]=$!;', '& { [[ ${commands[index]} != *Equiv* ]] || kill -TERM $$; }; pids[index]=$!;'))
        self.assertEqual(gate.returncode, 130, gate.stdout + gate.stderr)

    def test_gate_never_signals_a_recorded_process_group(self):
        # This copy of the gate records a live unrelated group for the orphaned Interp job, as if its ID were reused.
        decoy = subprocess.Popen(['sleep', '60'], start_new_session=True)
        self.addCleanup(decoy.wait)
        self.addCleanup(decoy.kill)
        gate, _ = self.stub_gate(kill='VeriTileInterp --replay', edit=(
            '& pids[index]=$!;', f'& pids[index]=$!; [[ ${{commands[index]}} != *Interp* ]] || pids[index]={decoy.pid};'))
        self.assertIn('exit ?  python3 scripts/check_fork_target.py VeriTileInterp --replay\n', gate.stdout)
        self.assertIsNone(decoy.poll())

    def test_test_axiom_output(self):
        relative = 'tests/lean/GateAxiomPrint.lean'
        self.probe(relative, 'axiom localWitness : True\n'
                             'theorem usesWitness : True := localWitness\n#print axioms usesWitness\n')
        direct = subprocess.run(['lake', 'env', 'lean', relative], cwd=ROOT,
                                text=True, capture_output=True, check=True).stdout
        self.assertIn('depends on axioms:', direct)
        with tempfile.TemporaryDirectory() as temp:
            log, allow = Path(temp) / 'log', Path(temp) / 'allow'
            allow.write_text('')
            for prefix, extra in [('', ['--test-file', relative]), (f'info: {relative}:3:0: ', [])]:
                with self.subTest(prefix=prefix):
                    log.write_text(prefix + direct)
                    result = run('check_test_sorry.py', str(log), '--allowlist', str(allow), *extra)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f'{relative}\tusesWitness\tlocalWitness', result.stderr)
            log.write_text(f"info: {relative}:3:0: 'T.cert' depends on axioms: [propext,\n"
                           " Classical.choice, Quot.sound, sorryAx]\n"
                           "info: foreign/Module.lean:1:0: 'outside' depends on axioms: [other]\n")
            result = run('check_test_sorry.py', str(log), '--allowlist', str(allow))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('T.cert\tsorryAx', result.stderr)
            allow.write_text(f'{relative}\tT.cert\tintentional test case\n')
            result = run('check_test_sorry.py', str(log), '--allowlist', str(allow))
            self.assertEqual(result.returncode, 0, result.stderr)
            log.write_text(log.read_text().replace('sorryAx]', 'sorryAx, other]'))
            result = run('check_test_sorry.py', str(log), '--allowlist', str(allow))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('T.cert\tother', result.stderr)

    def test_sources_that_hide_sorry_warnings_fail(self):
        # Each of these silenced the warning in a real build or `lake env lean` run (PR #605 reviews).
        # A body without any sorry source, so that each case depends only on its own rule.
        quiet = 'example : True := trivial\n'
        hiding = {
            'lakefile.toml': '[[lean_lib]]\nname = "FinalRegressions"\nleanOptions = { warn.sorry = false }\n',
            'library/lakefile.toml': 'moreLeanArgs = ["-Dwarn.sorry=false"]\n',
            'tests/lean/Quiet.lean': 'set_option warn.sorry false in\ntheorem t : 1 = 2 := sorry\n',
            'tests/lean/Guarded.lean': '/-- warning: declaration uses `sorry` -/\n#guard_msgs in\n' + quiet,
            # Round 3: one-token variants of the same hides.
            'tests/lean/DropWarning.lean': '#guard_msgs (drop warning) in\n' + quiet,
            'tests/lean/DropAll.lean': '#guard_msgs (drop all) in\n' + quiet,
            'tests/lean/QuotedOption.lean': 'set_option warn.«sorry» false in\n' + quiet,
            'tests/lean/LaxGuard.lean': ('/-- warning: declaration\nuses `sorry` -/\n'
                                         '#guard_msgs (whitespace := lax) in\n' + quiet),
            'tests/lean/SorryAx.lean': 'example : 1 = 2 := sorryAx _ false\n',
            'nested lakefile': '[[lean_lib]]\nname = "FinalRegressions"\nleanOptions = { warn = { sorry = false } }\n',
            # Round 4: a substring guard swallows the warning of an `admit` or `stop`.
            'tests/lean/SubstringWarning.lean': '/-- warning -/\n#guard_msgs (substring := true) in\n'
                                                'theorem t : 1 = 2 := by admit\n',
            # These two guards pass the substring rule, so only the warning-docstring rule catches them.
            'tests/lean/MultiLineWarning.lean': '/-- info: ok\n---\nWarning: declaration\n-/\n'
                                                '#guard_msgs (whitespace := lax) in\nexample : True := trivial\n',
            'tests/lean/SubstringGuard.lean': '/-- warning: declaration uses -/\n#guard_msgs (error, substring := true) in\n'
                                              'example : True := trivial\n',
            'tests/lean/ThenAdmit.lean': 'theorem t : 1 = 2 ∧ 1 = 2 := by constructor <;> admit\n',
            'tests/lean/BulletAdmit.lean': 'theorem t : 1 = 2 := by\n  · admit\n',
            'tests/lean/LineAdmit.lean': 'theorem t : 1 = 2 := by\n  admit\n',
            'tests/lean/Stop.lean': 'theorem t : 1 = 2 := by stop\n  simp\n',
            'tests/lean/LineStop.lean': 'theorem t : 1 = 2 := by\n  stop\n  simp\n',
            # Round 5: a substring guard that captures warnings, whatever produces the sorry.
            'tests/lean/AllGoals.lean': '#guard_msgs (substring := true) in\ntheorem t : 1 = 2 := by all_goals admit\n',
            'tests/lean/Try.lean': '#guard_msgs (substring := true) in\ntheorem t : 1 = 2 := by try admit\n',
            'tests/lean/First.lean': '#guard_msgs (substring := true) in\ntheorem t : 1 = 2 := by first | admit\n',
            'tests/lean/Case.lean': ('#guard_msgs (substring := true) in\ntheorem t : 1 = 2 ∧ 1 = 2 := by\n'
                                     '  constructor\n  case left => admit\n  case right => admit\n'),
            'tests/lean/Macro.lean': ('macro "trust" : tactic => `(tactic| admit)\n'
                                      '#guard_msgs (substring := true) in\ntheorem t : 1 = 2 := by trust\n'),
            'tests/lean/Compact.lean': '#guard_msgs(substring:=true) in\n' + quiet,
            'tests/lean/Split.lean': '#guard_msgs\n  (substring\n   := true) in\n' + quiet,
            'tests/lean/WarningSeverity.lean': '#guard_msgs (warning, substring := true) in\n' + quiet,
            'tests/lean/AllSeverity.lean': '#guard_msgs (all, substring := true) in\n' + quiet,
            'tests/lean/ErrorAndWarning.lean': '#guard_msgs (error, warning, substring := true) in\n' + quiet,
            # Round 6: Lean reads a comment in the guard header as whitespace.
            'tests/lean/BlockBefore.lean': '#guard_msgs /- x -/ (substring := true) in\n' + quiet,
            'tests/lean/LineBefore.lean': '#guard_msgs -- x\n  (substring := true) in\n' + quiet,
            'tests/lean/BlockInside.lean': '#guard_msgs (/- ) -/ substring := true) in\n' + quiet,
            'tests/lean/LineInside.lean': '#guard_msgs (substring := true -- x\n  ) in\n' + quiet,
            # Round 7: a guard that does not start its line, and command-level metaprogramming.
            'tests/lean/OpenIn.lean': 'open Nat in #guard_msgs (substring := true) in\n' + quiet,
            'tests/lean/GuardMacro.lean': ('macro "q " c:command : command => `(#guard_msgs (substring := true) in $c)\n'
                                           'q ' + quiet),
            'tests/lean/StringDashes.lean': '#eval "--" #guard_msgs (substring := true) in\n' + quiet,
            'tests/lean/NestedComment.lean': '/- a /- b -/ c -/ #guard_msgs (substring := true) in\n' + quiet,
            'tests/lean/PlainMacro.lean': 'macro "triv" : tactic => `(tactic| trivial)\n',
            'tests/lean/Elab.lean': 'open Lean Elab Command in\nelab "go" : command => pure ()\n',
            'tests/lean/Notation.lean': 'local notation "zero" => (0 : Nat)\n',
            'tests/lean/Infix.lean': 'infixl:65 " +++ " => Nat.add\n',
            # A '"' character literal does not open a string that would hide the guard after it.
            'tests/lean/CharQuote.lean': 'def c := \'"\'\n#guard_msgs (substring := true) in\n' + quiet,
        }
        for case, text in hiding.items():
            relative = 'lakefile.toml' if case == 'nested lakefile' else case
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / 'tests/lean').mkdir(parents=True)
                # Names, English and other guards that must stay allowed.
                (root / 'tests/lean/Clean.lean').write_text(
                    'theorem t : True := trivial  -- admit nothing; stop here\n'
                    'theorem admit (stop : Nat) : stop = stop := rfl\n'
                    'def f (x : Nat) := x.admit (stop := 1)\n'
                    'stop = tl.num_programs(0)\n'
                    '/-- info: 1 -/\n#guard_msgs in\n#eval 1\n'
                    '/-- error: no -/\n#guard_msgs (error, substring := true) in\n#eval f\n'
                    '/-- info: 1 -/\n#guard_msgs (info, substring := true) in\n#eval 1\n'
                    '/-- error: no -/\n#guard_msgs (error, drop info, substring := true) in\n#eval f\n'
                    # Checked with lake env lean: a `drop info` substring guard lets the warning through.
                    '#guard_msgs (drop info, substring := true) in\n#eval 1\n'
                    # Prose and strings that mention guards or metaprogramming (the first three are on main).
                    '-- Capture parser errors inside elaboration so #guard_msgs can check them;\n'
                    '-- putting unparseable syntax directly after #guard_msgs aborts command parsing.\n'
                    '-- elaboration-level #guard_msgs can intercept the diagnostic.\n'
                    '/-- The prefix loads both operands; a macro or syntax here is prose. -/\n'
                    'def s := "#guard_msgs (substring := true) in macro"\n'
                    'def c := \'"\'\n'
                    'theorem u (h : «syntax» = 1) : True := trivial\n'
                    'def q (l : List Nat) := l.prefix\n'
                    # Lean block comments nest, so this guard is still inside a comment.
                    '/- outer /- inner -/ #guard_msgs (substring := true) in still a comment -/\n')
                # The word in a comment line of a lakefile is fine.
                (root / 'lakefile.toml').write_text('name = "veritile"\n# no sorry here\n')
                allowlist = root / 'allowlist.txt'
                allowlist.write_text('')
                check = ['check_test_sorry.py', '--sources', '--root', str(root), '--allowlist', str(allowlist),
                         '--meta-allowlist', str(allowlist)]
                clean = run(*check)
                self.assertEqual(clean.returncode, 0, clean.stderr)
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
                (root / relative).write_text(text)
                rejected = run(*check)
                self.assertNotEqual(rejected.returncode, 0, case)
                self.assertIn(f'{relative}:', rejected.stderr)
        # An allowlisted declaration may use sorry on a line that names it; other lines may not.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'tests/lean').mkdir(parents=True)
            (root / 'tests/lean/Owed.lean').write_text('theorem owed : 1 = 2 := sorry\n')
            allowlist = root / 'allowlist.txt'
            allowlist.write_text('tests/lean/Owed.lean\towed\tproof owed by a ticket\n')
            metaprograms = root / 'metaprograms.txt'
            metaprograms.write_text('tests/lean/Owed.lean\ttriv\ta reviewed tactic macro\n')
            check = ['check_test_sorry.py', '--sources', '--root', str(root), '--allowlist', str(allowlist),
                     '--meta-allowlist', str(metaprograms)]
            # An allowlisted macro passes; another one in the same file does not.
            (root / 'tests/lean/Owed.lean').write_text('macro "triv" : tactic => `(tactic| trivial)\n')
            self.assertEqual(run(*check).returncode, 0)
            (root / 'tests/lean/Owed.lean').write_text('macro "triv" : tactic => `(tactic| trivial)\n'
                                                      'macro "triv2" : tactic => `(tactic| trivial)\n')
            rejected = run(*check)
            self.assertIn('tests/lean/Owed.lean:2: macro triv2', rejected.stderr)
            self.assertNotIn('Owed.lean:1:', rejected.stderr)
            # The two lists do not stand in for each other.
            allowlist.write_text('tests/lean/Owed.lean\ttriv2\twrong list\n')
            self.assertIn('macro triv2', run(*check).stderr)
            (root / 'tests/lean/Owed.lean').write_text('theorem triv : 1 = 2 := sorry\n')
            self.assertIn('tests/lean/Owed.lean:1: sorry', run(*check).stderr)
            allowlist.write_text('tests/lean/Owed.lean\towed\tproof owed by a ticket\n')
            (root / 'tests/lean/Owed.lean').write_text('theorem owed : 1 = 2 := sorry\n')
            accepted = run(*check)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            (root / 'tests/lean/Owed.lean').write_text('theorem owed : 1 = 2 := sorry\ntheorem owed2 : 1 = 2 := sorry\n')
            rejected = run(*check)
            self.assertIn('tests/lean/Owed.lean:2: sorry', rejected.stderr)
            self.assertNotIn('Owed.lean:1:', rejected.stderr)
        accepted = run('check_test_sorry.py', '--sources')  # this checkout
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

    def test_severity_substring_guards_let_the_warning_through(self):
        # The only substring guards --sources allows; the log scan must still see the sorry.
        relative = 'tests/lean/GateGuardProbe.lean'
        self.probe(relative, '#guard_msgs (error, substring := true) in\n'
                             'theorem veritileErrorGuardProbe : 1 = 2 := by all_goals admit\n'
                             '#guard_msgs (info, substring := true) in\n'
                             'theorem veritileInfoGuardProbe : 1 = 2 := by all_goals admit\n')
        ran = subprocess.run(['lake', 'env', 'lean', relative], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        with tempfile.TemporaryDirectory() as temp:
            log, allowlist = Path(temp) / 'command.log', Path(temp) / 'allowlist.txt'
            log.write_text(ran.stdout + ran.stderr)
            allowlist.write_text('')
            rejected = run('check_test_sorry.py', str(log), '--allowlist', str(allowlist))
            self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
            self.assertIn(f'SORRY\t{relative}\tveritileErrorGuardProbe', rejected.stderr)
            self.assertIn(f'SORRY\t{relative}\tveritileInfoGuardProbe', rejected.stderr)

    def test_frozen_statement_rejects_an_importing_module(self):
        owner = 'VeriTile.Staging.FrozenOwnerProbe'
        importer = 'VeriTile.Staging.FrozenImportProbe'
        name = 'frozenOwnerProbe'
        self.probe('VeriTile/Staging/FrozenOwnerProbe.lean', f'theorem {name} : True := True.intro\n')
        self.probe('VeriTile/Staging/FrozenImportProbe.lean', f'import {owner}\n')
        # The elaborated type is the constant True with no universe levels or project dependencies.
        digest = hashlib.sha256(b'(C True [])').hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            tsv = Path(temp) / 'Statements.tsv'
            args = ['--tsv', str(tsv), '--definitions', str(Path(temp) / 'Definitions.tsv')]

            def record(module):
                tsv.write_text(f'statement\tmodule\tsha256\tsigned\n{name}\t{module}\t{digest}\ttest\n')

            record(owner)
            accepted = run('check_frozen_statements.py', *args)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            record(importer)
            rejected = run('check_frozen_statements.py', *args)
            self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
            self.assertIn(f'{tsv.name}:2: {name}: recorded module {importer}, declared in {owner}', rejected.stderr)

    def test_frozen_statement_and_its_definitions(self):
        source = ('namespace VeriTileGateProbe\n'
                  'def limit : Nat := 4\n'
                  'def stub : Nat := sorry\n'
                  'def Small (n : Nat) : Prop := n < limit ∨ n < stub\n'
                  'theorem bound (n : Nat) : Small n → n < 10 := sorry\n'
                  'end VeriTileGateProbe\n')
        probe = self.probe('VeriTile/Staging/GateProbe.lean', source)
        with tempfile.TemporaryDirectory() as temp:
            tsv, definitions = Path(temp) / 'FrozenStatements.tsv', Path(temp) / 'FrozenDefinitions.tsv'
            tsv.write_text('statement\tmodule\tsha256\tsigned\n'
                           'VeriTileGateProbe.bound\tVeriTile.Staging.GateProbe\t-\ttest\n')

            def check(*flags):
                return run('check_frozen_statements.py', '--tsv', str(tsv), '--definitions', str(definitions), *flags)

            def passes(*flags):
                result = check(*flags)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('VeriTileGateProbe.bound: no fingerprint recorded', check().stderr)
            passes('--fill')
            self.assertEqual(sorted(line.split('\t')[0] for line in definitions.read_text().splitlines()[1:]),
                             ['VeriTileGateProbe.Small', 'VeriTileGateProbe.limit', 'VeriTileGateProbe.stub'])
            # Moving a stub to another line changes the position tag of its `sorry`, not its fingerprint.
            probe.write_text('\n\n' + source)
            moved = check()
            self.assertEqual(moved.returncode, 0, moved.stderr)
            # Renaming a bound variable or rewriting the proof changes neither fingerprint.
            probe.write_text(source.replace('(n : Nat) : Small n → n < 10 := sorry',
                                            '(m : Nat) : Small m → m < 10 := sorry'))
            same = check()
            self.assertEqual(same.returncode, 0, same.stderr)
            probe.write_text(source.replace('n < 10', 'n < 11'))
            edited = check()
            self.assertNotEqual(edited.returncode, 0, edited.stdout)
            self.assertIn('VeriTileGateProbe.bound: statement changed since sign-off', edited.stderr)
            # A definition used only inside another definition's body still changes the meaning.
            probe.write_text(source.replace('limit : Nat := 4', 'limit : Nat := 400'))
            redefined = check()
            self.assertNotEqual(redefined.returncode, 0, redefined.stdout)
            self.assertIn('VeriTileGateProbe.limit: definition changed since it was recorded; '
                          'affects VeriTileGateProbe.bound', redefined.stderr)
            self.assertNotIn('statement changed', redefined.stderr)
            self.assertNotEqual(check('--fill').returncode, 0)  # --fill never replaces a fingerprint
            before = definitions.read_text().splitlines()
            passes('--accept-definitions')
            after = definitions.read_text().splitlines()
            self.assertEqual([a == b for a, b in zip(before, after)], [True, True, False, True])
            passes()
            # A statement re-signed together with a definition it rests on: neither flag alone can do it.
            probe.write_text(source.replace('limit : Nat := 4', 'limit : Nat := 5').replace('n < 10', 'n < 12'))
            tsv.write_text(tsv.read_text().replace(tsv.read_text().splitlines()[1].split('\t')[2], '-'))
            self.assertNotEqual(check('--fill').returncode, 0)
            self.assertNotEqual(check('--accept-definitions').returncode, 0)
            passes('--fill', '--accept-definitions')
            passes()

    def test_frozen_statement_rejects_a_torn_build(self):
        # A build that fails after lean wrote the .olean keeps Lake's trace of the source before it (#798).
        module = 'VeriTile.Staging.FrozenTornProbe'
        signed, mutated = 'theorem frozenTornProbe : True := True.intro\n', 'theorem frozenTornProbe : 1 = 1 := rfl\n'
        probe = self.probe('VeriTile/Staging/FrozenTornProbe.lean', signed)
        trace = ROOT / '.lake/build/lib/lean/VeriTile/Staging/FrozenTornProbe.trace'
        digest = elaborate([('frozenTornProbe', module, '-', 'test')])[0]['frozenTornProbe'][1]

        def build():
            return subprocess.run(['lake', 'build', module], cwd=ROOT, text=True, capture_output=True)
        probe.write_text(mutated)
        built = build()
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        probe.write_text(signed)
        trace.chmod(0o444)
        torn = build()
        trace.chmod(0o644)
        self.assertNotEqual(torn.returncode, 0, 'Lake recorded the build it was meant to fail to record')
        # Lake's trace now matches the mutated source, and the .olean holds the signed one.
        probe.write_text(mutated)
        with tempfile.TemporaryDirectory() as temp:
            tsv, definitions = Path(temp) / 'Statements.tsv', Path(temp) / 'Definitions.tsv'
            tsv.write_text(f'statement\tmodule\tsha256\tsigned\nfrozenTornProbe\t{module}\t{digest}\ttest\n')
            definitions.write_text('definition\tsha256\n')
            rejected = run('check_frozen_statements.py', '--tsv', str(tsv), '--definitions', str(definitions))
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn(f'{module}: its .olean is not the build output that Lake recorded', rejected.stderr)

    def test_frozen_statement_rejects_a_source_newer_than_its_build(self):
        # A concurrent build can leave a consistent .olean and trace of a source that changed since (#798).
        module = 'VeriTile.Staging.FrozenStaleProbe'
        probe = self.probe('VeriTile/Staging/FrozenStaleProbe.lean', 'theorem frozenStaleProbe : True := True.intro\n')
        digest = elaborate([('frozenStaleProbe', module, '-', 'test')])[0]['frozenStaleProbe'][1]
        probe.write_text('theorem frozenStaleProbe : 1 = 1 := rfl\n')
        with tempfile.TemporaryDirectory() as temp:
            # The checker's own build is overtaken: a stub skips it and leaves the build of the signed source.
            lake = Path(temp, 'lake')
            lake.write_text(f'#!/bin/sh\ncase "$1 $2" in "build --no-build") ;; build\\ *) exit 0 ;; esac\n'
                            f'exec {shutil.which("lake")} "$@"\n')
            lake.chmod(0o755)
            tsv, definitions = Path(temp) / 'Statements.tsv', Path(temp) / 'Definitions.tsv'
            tsv.write_text(f'statement\tmodule\tsha256\tsigned\nfrozenStaleProbe\t{module}\t{digest}\ttest\n')
            definitions.write_text('definition\tsha256\n')
            rejected = run('check_frozen_statements.py', '--tsv', str(tsv), '--definitions', str(definitions),
                           env=dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}'))
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn('modules holding frozen statements changed during the check', rejected.stderr)

    def test_frozen_statement_rejects_a_torn_import(self):
        # The definitions under a statement are read from the .olean files of the modules it imports (#798).
        module, dependency = 'VeriTile.Staging.FrozenTornUserProbe', 'VeriTile.Staging.FrozenTornLimitProbe'
        signed, mutated = 'def frozenTornLimit : Nat := 4\n', 'def frozenTornLimit : Nat := 7\n'
        limit = self.probe('VeriTile/Staging/FrozenTornLimitProbe.lean', signed)
        self.probe('VeriTile/Staging/FrozenTornUserProbe.lean',
                   f'import {dependency}\ntheorem frozenTornUser : frozenTornLimit < 10 := by decide\n')
        trace = ROOT / '.lake/build/lib/lean/VeriTile/Staging/FrozenTornLimitProbe.trace'
        statements, definitions, _ = elaborate([('frozenTornUser', module, '-', 'test')])
        self.assertIn('frozenTornLimit', definitions)

        def build():
            return subprocess.run(['lake', 'build', module], cwd=ROOT, text=True, capture_output=True)
        limit.write_text(mutated)
        built = build()
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        limit.write_text(signed)
        trace.chmod(0o444)
        torn = build()
        trace.chmod(0o644)
        self.assertNotEqual(torn.returncode, 0, 'Lake recorded the build it was meant to fail to record')
        # Lake's trace of the import now matches the mutated source, and its .olean holds the signed one.
        limit.write_text(mutated)
        with tempfile.TemporaryDirectory() as temp:
            tsv, defs = Path(temp) / 'Statements.tsv', Path(temp) / 'Definitions.tsv'
            tsv.write_text(f'statement\tmodule\tsha256\tsigned\n'
                           f'frozenTornUser\t{module}\t{statements["frozenTornUser"][1]}\ttest\n')
            defs.write_text('definition\tsha256\n' + ''.join(f'{n}\t{d}\n' for n, d in sorted(definitions.items())))
            rejected = run('check_frozen_statements.py', '--tsv', str(tsv), '--definitions', str(defs))
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn(f'{dependency}: its .olean is not the build output that Lake recorded', rejected.stderr)

    def test_frozen_statement_rejects_an_olean_changed_while_read(self):
        module = 'VeriTile.Staging.FrozenTouchedProbe'
        self.probe('VeriTile/Staging/FrozenTouchedProbe.lean', 'theorem frozenTouchedProbe : True := True.intro\n')
        digest = elaborate([('frozenTouchedProbe', module, '-', 'test')])[0]['frozenTouchedProbe'][1]
        olean = ROOT / '.lake/build/lib/lean/VeriTile/Staging/FrozenTouchedProbe.olean'
        with tempfile.TemporaryDirectory() as temp:
            # A stub rewrites the .olean in place, same bytes, as the fingerprint program starts.
            lake = Path(temp, 'lake')
            lake.write_text(f'#!/bin/sh\ncase "$1 $2" in "env lean") cp {olean} {temp}/o; cat {temp}/o >{olean} ;; esac\n'
                            f'exec {shutil.which("lake")} "$@"\n')
            lake.chmod(0o755)
            tsv, definitions = Path(temp) / 'Statements.tsv', Path(temp) / 'Definitions.tsv'
            tsv.write_text(f'statement\tmodule\tsha256\tsigned\nfrozenTouchedProbe\t{module}\t{digest}\ttest\n')
            definitions.write_text('definition\tsha256\n')
            rejected = run('check_frozen_statements.py', '--tsv', str(tsv), '--definitions', str(definitions),
                           env=dict(os.environ, PATH=f'{temp}:{os.environ["PATH"]}'))
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn(f'{module}: its .olean changed while the check read it', rejected.stderr)


    def signed_declaration_probe(self, suffix, name, source):
        """Record a scratch declaration using the elaborator, never a sign-off flag."""
        module = f'VeriTile.Staging.{suffix}'
        probe = self.probe(f'VeriTile/Staging/{suffix}.lean', source)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tsv = Path(temp.name) / 'Statements.tsv'
        defs = Path(temp.name) / 'Definitions.tsv'
        statements, definitions, _ = elaborate([(name, module, '-', 'test')])
        owner, digest = statements[name]
        self.assertEqual(owner, module)
        tsv.write_text(f'statement\tmodule\tsha256\tsigned\n{name}\t{module}\t{digest}\ttest\n')
        defs.write_text('definition\tsha256\n' + ''.join(
            f'{n}\t{d}\n' for n, d in sorted(definitions.items())))
        before = tsv.read_bytes(), defs.read_bytes()

        def check(text):
            probe.write_text(text)
            result = run('check_frozen_statements.py', '--tsv', str(tsv), '--definitions', str(defs))
            self.assertEqual((tsv.read_bytes(), defs.read_bytes()), before)
            return result

        accepted = check(source)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        return definitions, check

    def test_frozen_auxiliary_module_and_numbering(self):
        name = 'FrozenAux.client'
        source = ('namespace FrozenAux\n'
                  'def data._proof_9 : Nat := 1\n'
                  'private def shift (n : Nat) := n + data._proof_9\n'
                  'theorem cert._aux_7 (n : Nat) : shift n = shift n := rfl\n'
                  'def client : ∀ n, shift n = shift n := cert._aux_7\n'
                  'end FrozenAux\n')

        def run_client(module, code):
            path = self.probe(f'VeriTile/Staging/{module}.lean', code)
            _, definitions, _ = elaborate([(name, f'VeriTile.Staging.{module}', '-', 'test')])
            return path, definitions

        _, original = run_client('FrozenAuxBefore', source)
        alternate = source.replace('_aux_7', '_proof_42').replace(':= rfl', ':= Eq.trans rfl rfl')
        path, moved = run_client('FrozenAuxAfter', alternate)
        self.assertEqual(original, moved)
        self.assertIn('_private._.0.FrozenAux.shift', moved)
        self.assertIn('FrozenAux.data._proof_9', moved)
        self.assertFalse(any(key.startswith('FrozenAux.cert.') for key in moved))
        path.write_text(alternate.replace('(n : Nat) : shift n =', '(n : Nat) : shift n + 0 ='))
        _, changed, _ = elaborate([(name, 'VeriTile.Staging.FrozenAuxAfter', '-', 'test')])
        self.assertNotEqual(moved[name], changed[name])

    def test_frozen_content_reaches_all_references(self):
        # Records from the elaborator contain numbered references in expression
        # positions and escaped literal text everywhere else.
        ref = '\ue0000;'
        definitions = {'g.match_1': 'def : A := B', 'p': 'def : ' + ref, 'q': 'def : ' + ref,
                       'literal': 'def : (T "\ue000;0;")'}
        meta = {0: ('g.match_1', 'matcher', None, ['u', 'v'])}

        def rows(ds, md):
            return content_fingerprints({'s': ('Main', ref)}, ds, {}, md)

        before = rows(definitions, meta)
        for after in (rows(dict(definitions, **{'g.match_1': 'def : A := C'}), meta),
                      rows(definitions, {0: ('g.match_1', 'matcher', None, ['v', 'u'])})):
            self.assertNotEqual(before[0]['s'], after[0]['s'])
            for parent in ('p', 'q'):
                self.assertNotEqual(before[1][parent], after[1][parent])
            self.assertEqual(before[1]['literal'], after[1]['literal'])
        self.assertNotIn('g.match_1', before[1])
        self.assertEqual(before[1]['literal'], hashlib.sha256('def : (T "\ue0000;")'.encode()).hexdigest())

    def test_frozen_private_auxiliary_collision(self):
        declarations = {'A': 'def : Bool := true', 'B': 'def : Bool := false'}
        for kind in (None, 'matcher'):
            metadata = {i: (name, kind, 'same', []) for i, name in enumerate(declarations)}
            with self.assertRaisesRegex(ValueError, 'conflicting private'):
                content_fingerprints({}, declarations, {}, metadata)

    def test_signed_structure_freezes_constructor_and_projections(self):
        name = 'VeriTileGateStructure.Record'
        source = ('namespace VeriTileGateStructure\n'
                  'structure Parent where\n  payload : Nat\n'
                  'structure Record extends Parent where\n  extra : Nat\n'
                  'end VeriTileGateStructure\n')
        definitions, check = self.signed_declaration_probe('FrozenStructureProbe', name, source)
        rejected = check(source.replace('extra : Nat', 'extra : Bool'))
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        for member in ('mk', 'extra'):
            self.assertIn(f'{name}.{member}: definition changed since it was recorded; affects {name}',
                          rejected.stderr)
        self.assertTrue({name, f'{name}.mk', f'{name}.extra', f'{name}.toParent'} <= definitions.keys())
        renamed = check(source.replace('extra : Nat', 'renamed : Nat'))
        self.assertNotEqual(renamed.returncode, 0, renamed.stdout)
        self.assertIn(f'{name}.renamed: not recorded, and now under {name}', renamed.stderr)
        restored = check(source)
        self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_signed_inductive_freezes_constructor_set_and_order(self):
        name = 'VeriTileGateInductive.Choice'
        source = ('namespace VeriTileGateInductive\ninductive Choice where\n'
                  '  | first\n  | second (n : Nat)\nend VeriTileGateInductive\n')
        definitions, check = self.signed_declaration_probe('FrozenInductiveProbe', name, source)
        cases = [
            ('add', source.replace('  | second (n : Nat)\n', '  | second (n : Nat)\n  | third\n'),
             f'{name}.third: not recorded, and now under {name}'),
            ('remove', source.replace('  | second (n : Nat)\n', ''),
             f'{name}.second: recorded, but no signed statement depends on it any more'),
            ('reorder', source.replace('  | first\n  | second (n : Nat)\n', '  | second (n : Nat)\n  | first\n'),
             f'{name}: statement changed since sign-off'),
        ]
        for label, edited, message in cases:
            with self.subTest(label=label):
                rejected = check(edited)
                self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                self.assertIn(message, rejected.stderr)
        self.assertTrue({name, f'{name}.first', f'{name}.second'} <= definitions.keys())
        restored = check(source)
        self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_signed_definition_freezes_body_and_its_dependencies(self):
        name = 'VeriTileGateDefinition.signed'
        dependency = 'VeriTileGateDefinition.base'
        source = ('namespace VeriTileGateDefinition\ndef base : Nat := 4\n'
                  'def signed : Nat := base + 1\nend VeriTileGateDefinition\n')
        definitions, check = self.signed_declaration_probe('FrozenDefinitionProbe', name, source)
        for member, edited in [(name, source.replace('base + 1', 'base + 2')),
                               (dependency, source.replace('base : Nat := 4', 'base : Nat := 5'))]:
            with self.subTest(member=member):
                rejected = check(edited)
                self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                self.assertIn(f'{member}: definition changed since it was recorded; affects {name}', rejected.stderr)
                self.assertNotIn('statement changed', rejected.stderr)
        self.assertTrue({name, dependency} <= definitions.keys())
        restored = check(source)
        self.assertEqual(restored.returncode, 0, restored.stderr)


    def test_signed_inductive_freezes_parameter_index_and_binder_info(self):
        name = 'VeriTileGateIndices.T'
        source = ('namespace VeriTileGateIndices\n'
                  'inductive T : Nat → Type where\n  | mk {n : Nat} (value : Nat) : T n\n'
                  'end VeriTileGateIndices\n')
        _, check = self.signed_declaration_probe('FrozenIndicesProbe', name, source)
        cases = [
            # The constructor uses the same implicit binder in both versions.
            # Disable automatic promotion so only the parameter/index counts differ.
            ('index', source.replace('inductive T',
                                     'set_option inductive.autoPromoteIndices false in\ninductive T')),
            ('binder', source.replace('(value : Nat)', '{value : Nat}')),
        ]
        for label, edited in cases:
            with self.subTest(label=label):
                rejected = check(edited)
                self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                self.assertIn(f'{name}: statement changed since sign-off', rejected.stderr)
        restored = check(source)
        self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_signed_structure_freezes_all_parent_fields(self):
        prefix = 'VeriTileGateParents'
        name = f'{prefix}.Child'
        source = ('namespace VeriTileGateParents\n'
                  'structure Grand where\n  payload : Nat\n'
                  'structure Parent extends Grand where\n  flag : Bool\n'
                  'structure Child extends Parent where\n  extra : Nat\n'
                  'end VeriTileGateParents\n')
        definitions, check = self.signed_declaration_probe('FrozenParentsProbe', name, source)
        for field, new in [('payload', 'renamedPayload'), ('flag', 'renamedFlag')]:
            with self.subTest(field=field):
                rejected = check(source.replace(f'  {field} :', f'  {new} :'))
                self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                self.assertIn(f'{name}: statement changed since sign-off', rejected.stderr)
        self.assertTrue({f'{prefix}.Grand.payload', f'{prefix}.Parent.flag'} <= definitions.keys())
        restored = check(source)
        self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_signed_structure_freezes_default_values(self):
        prefix = 'VeriTileGateDefaults'
        name = f'{prefix}.Record'
        source = ('namespace VeriTileGateDefaults\n'
                  'structure Parent where\n  payload : Nat := 1\n'
                  'structure Record extends Parent where\n  value : Nat := 4\n  flag : Bool\n'
                  'end VeriTileGateDefaults\n')
        definitions, check = self.signed_declaration_probe('FrozenDefaultsProbe', name, source)
        cases = [
            ('add', source.replace('flag : Bool', 'flag : Bool := true'),
             f'{name}.flag._default: not recorded, and now under {name}'),
            ('remove', source.replace('value : Nat := 4', 'value : Nat'),
             f'{name}.value._default: recorded, but no signed statement depends on it any more'),
            ('value', source.replace('value : Nat := 4', 'value : Nat := 5'),
             f'{name}.value._default: definition changed since it was recorded; affects {name}'),
            ('inherited', source.replace('payload : Nat := 1', 'payload : Nat := 2'),
             f'{prefix}.Parent.payload._default: definition changed since it was recorded; affects {name}'),
        ]
        for label, edited, message in cases:
            with self.subTest(label=label):
                rejected = check(edited)
                self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                self.assertIn(message, rejected.stderr)
        self.assertTrue({f'{name}.value._default', f'{prefix}.Parent.payload._default'} <= definitions.keys())
        restored = check(source)
        self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_signed_opaque_and_partial_roots_are_rejected(self):
        module = 'VeriTile.Staging.FrozenHiddenBodyProbe'
        prefix = 'VeriTileGateHiddenBody'
        self.probe('VeriTile/Staging/FrozenHiddenBodyProbe.lean',
                   'namespace VeriTileGateHiddenBody\n'
                   'opaque hidden : Nat := 1\n'
                   'partial def loop (n : Nat) : Nat := if n = 0 then 0 else loop (n - 1)\n'
                   'end VeriTileGateHiddenBody\n')
        with tempfile.TemporaryDirectory() as temp:
            tsv = Path(temp) / 'Statements.tsv'
            definitions = Path(temp) / 'Definitions.tsv'
            definitions.write_text('definition\tsha256\n')
            for short, ty in [('hidden', '(C Nat [])'), ('loop', '(P (C Nat []) (C Nat []))')]:
                with self.subTest(name=short):
                    name = f'{prefix}.{short}'
                    digest = hashlib.sha256(ty.encode()).hexdigest()
                    tsv.write_text(f'statement\tmodule\tsha256\tsigned\n{name}\t{module}\t{digest}\ttest\n')
                    before = tsv.read_bytes(), definitions.read_bytes()
                    rejected = run('check_frozen_statements.py', '--tsv', str(tsv),
                                   '--definitions', str(definitions))
                    self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                    self.assertIn(f'{name}: unsupported signed declaration', rejected.stderr)
                    self.assertEqual((tsv.read_bytes(), definitions.read_bytes()), before)


    def test_signed_structure_class_marker(self):
        name = 'VeriTileGateClassStructure.Record'
        ordinary = ('namespace VeriTileGateClassStructure\n'
                    'structure Record where\n  field : Nat\n'
                    'end VeriTileGateClassStructure\n')
        is_class = ordinary.replace('structure Record', 'class Record')
        cases = [('toClass', ordinary, is_class), ('fromClass', is_class, ordinary)]
        for label, source, edited in cases:
            with self.subTest(direction=label):
                _, check = self.signed_declaration_probe(f'FrozenClassStructure_{label}', name, source)
                rejected = check(edited)
                self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                self.assertIn(f'{name}: statement changed since sign-off', rejected.stderr)
                self.assertNotIn('definition changed', rejected.stderr)
                restored = check(source)
                self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_signed_structure_ancestor_class_marker(self):
        ordinary = ('namespace VeriTileGateClassAncestor\n'
                    'structure Parent where\n  field : Nat\n'
                    'structure Child extends Parent where\n  flag : Bool\n'
                    'structure Grandchild extends Child where\n  extra : Nat\n'
                    'end VeriTileGateClassAncestor\n')
        is_class = ordinary.replace('structure Parent', 'class Parent')
        for leaf in ('Child', 'Grandchild'):
            name = f'VeriTileGateClassAncestor.{leaf}'
            for label, source, edited in [('toClass', ordinary, is_class), ('fromClass', is_class, ordinary)]:
                with self.subTest(leaf=leaf, direction=label):
                    _, check = self.signed_declaration_probe(f'FrozenClassAncestor_{leaf}_{label}', name, source)
                    rejected = check(edited)
                    self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                    self.assertIn(f'{name}: statement changed since sign-off', rejected.stderr)
                    self.assertNotIn('definition changed', rejected.stderr)
                    restored = check(source)
                    self.assertEqual(restored.returncode, 0, restored.stderr)

    def test_signed_inductive_class_marker(self):
        name = 'VeriTileGateClassInductive.Choice'
        ordinary = ('namespace VeriTileGateClassInductive\n'
                    'inductive Choice where\n  | left\n  | right (value : Nat)\n'
                    'end VeriTileGateClassInductive\n')
        is_class = ordinary.replace('inductive Choice', 'class inductive Choice')
        cases = [('toClass', ordinary, is_class), ('fromClass', is_class, ordinary)]
        for label, source, edited in cases:
            with self.subTest(direction=label):
                _, check = self.signed_declaration_probe(f'FrozenClassInductive_{label}', name, source)
                rejected = check(edited)
                self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
                self.assertIn(f'{name}: statement changed since sign-off', rejected.stderr)
                self.assertNotIn('definition changed', rejected.stderr)
                restored = check(source)
                self.assertEqual(restored.returncode, 0, restored.stderr)


class FrozenTablesAgainstBase(unittest.TestCase):
    """check_frozen_base.py on a throwaway repository.

    `main` holds the recorded tables and then moves on (it adds P.later), and the
    branch `pr` commits its edits, so HEAD, the merge base and the tip of main differ.
    """
    STATEMENTS = ('statement\tmodule\tsha256\tsigned\n'
                  f'P.kept\tVeriTile.Dist.Kept\t{"a" * 64}\tbase\n'
                  f'P.other\tVeriTile.Dist.Other\t{"b" * 64}\tbase\n'
                  f'P.staged\tVeriTile.Staging.Dist.Spec\t{"f" * 64}\tbase\n')
    DEFINITIONS = f'definition\tsha256\nP.Def\t{"d" * 64}\n'
    TABLES = Path('documents/dist')

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=gate', '-c', 'user.email=gate@example.invalid',
                        '-c', 'commit.gpgsign=false', *args], cwd=self.repo, check=True, capture_output=True)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.tsv = self.repo / self.TABLES / 'FrozenStatements.tsv'
        self.definitions = self.repo / self.TABLES / 'FrozenDefinitions.tsv'
        self.tsv.parent.mkdir(parents=True)
        self.git('init', '-q', '-b', 'main')
        self.commit(self.STATEMENTS, self.DEFINITIONS)
        self.git('branch', 'pr')
        self.commit(self.STATEMENTS + f'P.later\tVeriTile.Dist.Later\t{"9" * 64}\tlater\n')
        self.git('checkout', '-q', 'pr')

    def commit(self, statements=None, definitions=None):
        if statements is not None:
            self.tsv.write_text(statements)
        if definitions is not None:
            self.definitions.write_text(definitions)
        self.git('add', '-A')
        self.git('commit', '-qm', 'tables')

    def check(self, override=None, main='main', witness_anchor=None):
        env = {k: v for k, v in os.environ.items() if k != 'VERITILE_FROZEN_OVERRIDE'}
        if override is not None:
            env['VERITILE_FROZEN_OVERRIDE'] = override
        extra = ['--witness-anchor', witness_anchor] if witness_anchor is not None else []
        return run('check_frozen_base.py', '--repo', str(self.repo), *(['--main', main] if main else []),
                   *extra, env=env)

    def rejects(self, message, **check):
        rejected = self.check(**check)
        self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertIn(message, rejected.stderr)

    def test_deleted_row_fails(self):
        self.commit(self.STATEMENTS.replace(self.STATEMENTS.splitlines()[2] + '\n', ''))
        self.rejects(f'FrozenStatements.tsv: P.other: recorded VeriTile.Dist.Other {"b" * 64} base, now deleted')

    def test_changed_fingerprint_fails(self):
        self.commit(self.STATEMENTS.replace('a' * 64, 'c' * 64))
        self.rejects(f'P.kept: recorded VeriTile.Dist.Kept {"a" * 64} base, now VeriTile.Dist.Kept {"c" * 64} base')
        # What --accept-definitions would do to a recorded definition.
        self.commit(self.STATEMENTS, self.DEFINITIONS.replace('d' * 64, 'e' * 64))
        self.rejects(f'FrozenDefinitions.tsv: P.Def: recorded {"d" * 64}, now {"e" * 64}')

    def test_changed_signed_text_fails(self):
        self.commit(self.STATEMENTS.replace(f'{"a" * 64}\tbase', f'{"a" * 64}\tapproved by the user'))
        self.rejects(f'P.kept: recorded VeriTile.Dist.Kept {"a" * 64} base, '
                     f'now VeriTile.Dist.Kept {"a" * 64} approved by the user')

    def test_module_moves_only_out_of_staging_with_the_same_fingerprint(self):
        # The move to a main target that the contributor guide prescribes.
        self.commit(self.STATEMENTS.replace('VeriTile.Staging.Dist.Spec', 'VeriTile.Dist.Spec'))
        accepted = self.check()
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn('[moved] P.staged: VeriTile.Staging.Dist.Spec → VeriTile.Dist.Spec', accepted.stdout)
        self.commit(self.STATEMENTS.replace(f'VeriTile.Staging.Dist.Spec\t{"f" * 64}', f'VeriTile.Dist.Spec\t{"c" * 64}'))
        self.rejects(f'P.staged: recorded VeriTile.Staging.Dist.Spec {"f" * 64} base, now VeriTile.Dist.Spec {"c" * 64}')
        # Back into staging, where `sorry` is allowed, is not a move.
        self.commit(self.STATEMENTS.replace('VeriTile.Dist.Kept', 'VeriTile.Staging.Dist.Kept'))
        self.rejects(f'P.kept: recorded VeriTile.Dist.Kept {"a" * 64} base, now VeriTile.Staging.Dist.Kept')

    def test_added_unfilled_row_passes(self):
        self.commit(self.STATEMENTS + 'P.new\tVeriTile.Dist.New\t-\tnew\n')
        accepted = self.check()
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn('(3 FrozenStatements.tsv row(s), 1 new; 1 FrozenDefinitions.tsv row(s), 0 new)', accepted.stdout)

    def test_override_allows_exactly_the_named_rows(self):
        self.commit(self.STATEMENTS.replace('a' * 64, 'c' * 64), self.DEFINITIONS.replace('d' * 64, 'e' * 64))
        self.assertNotEqual(self.check().returncode, 0)
        self.assertNotEqual(self.check('P.kept').returncode, 0)  # P.Def is still not named
        self.assertNotEqual(self.check('P.kept,P.Def,P.other').returncode, 0)  # P.other did not change
        accepted = self.check('P.kept, P.Def')
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn("[override] VERITILE_FROZEN_OVERRIDE is set: 'P.kept, P.Def'", accepted.stdout)
        self.assertIn('[override] FrozenStatements.tsv: P.kept: recorded', accepted.stdout)
        self.assertIn('[override] FrozenDefinitions.tsv: P.Def: recorded', accepted.stdout)
        self.commit(self.STATEMENTS, self.DEFINITIONS)
        self.assertIn("[override] VERITILE_FROZEN_OVERRIDE is set: ''", self.check('').stdout)
        self.assertNotIn('[override]', self.check().stdout)

    def test_gate_never_inherits_the_override(self):
        self.assertIn('\nunset VERITILE_FROZEN_OVERRIDE\n', (ROOT / 'scripts/local_gate.sh').read_text())

    def test_symlinked_table_or_directory_fails(self):
        shadow = self.tsv.with_name('Shadow.tsv')
        shadow.write_text(self.STATEMENTS.replace(self.STATEMENTS.splitlines()[1] + '\n', ''))
        self.tsv.unlink()
        self.tsv.symlink_to(shadow.name)
        self.rejects('documents/dist/FrozenStatements.tsv is a symbolic link')
        self.tsv.unlink()
        shadow.rename(self.tsv)
        copy = self.repo / 'documents/copy'
        self.tsv.parent.rename(copy)
        (self.repo / self.TABLES).symlink_to('copy')
        self.rejects('documents/dist is a symbolic link')

    def gate(self, *names, self_witnessed=None):
        """Commit a witness gate whose PENDING baseline lists `names` (and optional SELF_WITNESSED)."""
        path = self.repo / 'scripts/check_frozen_witnesses.py'
        path.parent.mkdir(exist_ok=True)
        text = "LEGACY = set()\nPENDING = frozenset('''\n" + '\n'.join(names) + "\n'''.split())\n"
        if self_witnessed is not None:
            text += "SELF_WITNESSED = frozenset('''\n" + '\n'.join(self_witnessed) + "\n'''.split())\n"
        path.write_text(text)
        self.commit()

    def test_pending_baseline_only_shrinks(self):
        # The PR that introduces the gate: the merge base has no list, so nothing constrains it.
        self.gate('P.kept', 'P.other')
        accepted = self.check()
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertNotIn('PENDING', accepted.stdout)
        # Merge it, so the merge base of later PRs records the list.
        self.git('checkout', '-q', 'main')
        self.git('merge', '-q', '--no-edit', 'pr')
        self.git('checkout', '-q', 'pr')
        self.gate('P.kept')  # a witness landed for P.other
        accepted = self.check()
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn('1 PENDING name(s), 0 new', accepted.stdout)
        # The reviewer's mutation on #847: sign a new row and list it as pending.
        self.commit(self.STATEMENTS + f'P.new\tVeriTile.Dist.New\t{"e" * 64}\tnew\n')
        self.gate('P.kept', 'P.new')
        self.rejects('may only shrink (#1053), but it gained, since the merge base')
        self.rejects('\nP.new')
        self.assertNotIn('P.kept', self.check().stderr)
        script = self.repo / 'scripts/check_frozen_witnesses.py'
        script.write_text('PENDING = set()\n')
        self.rejects('cannot find the PENDING baseline in scripts/check_frozen_witnesses.py at the working tree')
        # A second or augmented assignment after the literal (the reviewer's mutation on #1081) fails.
        self.gate('P.kept')
        kept = script.read_text()
        for extra in ("PENDING = PENDING | {'P.new'}\n", "PENDING |= {'P.new'}\n"):
            script.write_text(kept + extra)
            self.rejects('it needs exactly one assignment PENDING')
        script.write_text(kept)
        # Deleting or renaming the script after the merge fails closed (the reviewer's mutation on #1081).
        script.unlink()
        self.rejects('cannot find the PENDING baseline in scripts/check_frozen_witnesses.py at the working tree')
        # Once a deletion is on main, a later PR that brings the script back with a grown list still fails.
        self.git('checkout', '-q', '-f', 'main')
        self.git('rm', '-q', 'scripts/check_frozen_witnesses.py')
        self.git('commit', '-qm', 'delete the gate')
        self.git('checkout', '-q', '-B', 'pr', 'main')
        self.gate('P.kept', 'P.new')
        self.rejects('the witness gate scripts/check_frozen_witnesses.py is missing at the merge base')

    def test_witness_anchor_requires_gate_even_without_path_history(self):
        # Regression for #1081 / #1089: once the introducing commit is an ancestor of the merge base,
        # the witness script is required even when `git log -- scripts/check_frozen_witnesses.py` is empty
        # (for example after a rename or history filter). Removing `--is-ancestor` makes this test fail.
        anchor = subprocess.run(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'],
                                text=True, capture_output=True, check=True).stdout.strip()
        # With the anchor as an ancestor of the merge base and no witness script at the path, both a missing
        # working-tree script and a newly added working-tree script must fail closed.
        self.rejects('cannot find the PENDING baseline in scripts/check_frozen_witnesses.py at the working tree',
                     witness_anchor=anchor)
        self.gate('P.kept')
        self.rejects('the witness gate scripts/check_frozen_witnesses.py is missing at the merge base',
                     witness_anchor=anchor)
        # When the anchor is not an ancestor of the merge base (here, the PR commit ahead of main),
        # introducing the gate for the first time still passes.
        pr_head = subprocess.run(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'],
                                 text=True, capture_output=True, check=True).stdout.strip()
        accepted = self.check(witness_anchor=pr_head)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

    def test_hosted_skip_list_may_only_shrink(self):
        # Owner decision of 2026-12-11 (list 5, item 5): a widened skip list drops signed statements
        # from the hosted checks, so a new module needs the coordinator's override.
        skip = self.repo / 'scripts/ci-hosted-skip.txt'
        skip.parent.mkdir(exist_ok=True)
        skip.write_text('# list\nbench.Big\tneeds 30 GiB\n')
        self.commit()
        introduced = self.check()  # no list at the merge base: no constraint
        self.assertEqual(introduced.returncode, 0, introduced.stderr)
        self.git('checkout', '-q', 'main')
        self.git('merge', '-q', '--no-edit', 'pr')
        self.git('checkout', '-q', 'pr')
        skip.write_text('# list\nbench.Big\tneeds 31 GiB\n')  # a new reason is not a new module
        self.commit()
        reasoned = self.check()
        self.assertEqual(reasoned.returncode, 0, reasoned.stderr)
        self.assertIn('1 hosted-skip module(s), 0 new', reasoned.stdout)
        skip.write_text('bench.Big\tneeds 31 GiB\nbench.Other\tneeds 20 GiB\n')
        self.commit()
        self.rejects('scripts/ci-hosted-skip.txt: bench.Other: added since merge base')
        accepted = self.check(override='hosted-skip:bench.Other')
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn('[override] scripts/ci-hosted-skip.txt: bench.Other: added since merge base', accepted.stdout)
        skip.write_text('# empty now\n')
        self.commit()
        shrunk = self.check()
        self.assertEqual(shrunk.returncode, 0, shrunk.stderr)
        self.assertIn('0 hosted-skip module(s), 0 new', shrunk.stdout)
        # Deleting it would let a later PR start a new list without the override.
        skip.unlink()
        self.commit()
        self.rejects('scripts/ci-hosted-skip.txt exists at the merge base')

    def test_self_witnessed_growth_requires_override(self):
        # Regression for #1089: adding a name to SELF_WITNESSED fails unless VERITILE_FROZEN_OVERRIDE
        # names it explicitly; removing a name (replacing SELF with a real witness) always passes.
        self.gate('P.kept', self_witnessed=['P.self1'])
        self.git('checkout', '-q', 'main')
        self.git('merge', '-q', '--no-edit', 'pr')
        self.git('checkout', '-q', 'pr')
        # Shrinking SELF_WITNESSED passes without override.
        self.gate('P.kept', self_witnessed=[])
        shrunk = self.check()
        self.assertEqual(shrunk.returncode, 0, shrunk.stderr)
        self.assertIn('0 SELF_WITNESSED name(s), 0 new', shrunk.stdout)
        # Adding a new name without override exits 1.
        self.gate('P.kept', self_witnessed=['P.self1', 'P.self2'])
        self.rejects('SELF_WITNESSED: P.self2: added since merge base')
        # Naming a different/stale entry in override still exits 1.
        self.rejects('VERITILE_FROZEN_OVERRIDE names P.stale, which did not change', override='P.self2,P.stale')
        # Naming the added entry in VERITILE_FROZEN_OVERRIDE exits 0.
        accepted = self.check(override='P.self2')
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn('[override] SELF_WITNESSED: P.self2: added since merge base', accepted.stdout)
        self.assertIn('2 SELF_WITNESSED name(s), 1 new', accepted.stdout)
        # A second or augmented assignment on SELF_WITNESSED fails closed.
        script = self.repo / 'scripts/check_frozen_witnesses.py'
        kept = script.read_text()
        for extra in ("SELF_WITNESSED = SELF_WITNESSED | {'P.self3'}\n", "SELF_WITNESSED |= {'P.self3'}\n"):
            script.write_text(kept + extra)
            self.rejects('it needs exactly one assignment SELF_WITNESSED')
        script.write_text(kept)

    def test_fails_closed_without_main_or_merge_base(self):
        self.rejects('no main ref found among nosuchref', main='nosuchref')
        # A local `main` is not a candidate; this repository has no fork/main or origin/main.
        self.rejects('no main ref found among fork/main, origin/main', main=None)
        self.git('checkout', '-q', '--orphan', 'unrelated')
        self.commit(self.STATEMENTS + '# unrelated history\n')  # a different tree, so not the base commit again
        self.git('checkout', '-q', 'pr')
        self.rejects('no merge base of HEAD and unrelated', main='unrelated')


if __name__ == '__main__':
    # The gate stops its jobs with INT even when it was started with INT ignored.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    unittest.main()
