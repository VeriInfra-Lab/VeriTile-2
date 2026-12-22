#!/usr/bin/env python3
"""The gate prints a failing step's distinct `error:` lines before its tail (#1299), runs its
read-only pools (#1456), and passes the expected environment to scripts/equiv (#2398).

FailingStepReport runs scripts/local_gate.sh --no-lean with every python3 command stubbed:
check_docs.py prints the failing log and exits 1, check_ledger_summary.py prints the passing log and
exits 0. ReadOnlyPools runs the full gate with python3, lake, uv and bash stubbed and checks where and
how the class-A and class-B pools run, and how consecutive serial builds join into one Lake call;
EquivEnv runs local_gate.sh in both --no-lean and Lean modes to verify the scripts/equiv environment
variables, v3-interp-refs build ordering, and mutation detection; TreeCheck runs
scripts/check_tree_clean.sh in a scratch repository.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAILING = 'python3 scripts/check_docs.py'
PASSING = 'python3 scripts/check_ledger_summary.py'


class FailingStepReport(unittest.TestCase):
    def gate(self, failing, passing=()):
        """The gate's report lines under each of the two stubbed commands."""
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, 'failing').write_text(''.join(f'{line}\n' for line in failing))
            Path(temp, 'passing').write_text(''.join(f'{line}\n' for line in passing))
            stubs = Path(temp, 'bin')
            stubs.mkdir()
            (stubs / 'python3').write_text(f'#!/bin/sh\ncase "$*" in\n'
                                           f'  scripts/check_docs.py) cat "{temp}/failing"; exit 1 ;;\n'
                                           f'  scripts/check_ledger_summary.py) cat "{temp}/passing" ;;\nesac\n')
            (stubs / 'python3').chmod(0o755)
            env = dict(os.environ, PATH=f'{stubs}:{os.environ["PATH"]}', TMPDIR=temp, VERITILE_GATE_JOBS='1')
            result = subprocess.run([shutil.which('bash'), str(ROOT / 'scripts/local_gate.sh'), '--no-lean'],
                                    cwd=ROOT, env=env, text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        blocks, current = {}, None
        for line in result.stdout.splitlines():
            if line.startswith('exit '):
                current = blocks.setdefault(line, [])
            elif current is not None and line.startswith('    '):
                current.append(line[4:])
        self.assertEqual(blocks[f'exit 0  {PASSING}'], [])
        return blocks[f'exit 1  {FAILING}']

    def test_an_early_error_appears_once_before_the_tail(self):
        log = ['a.lean:3:0: error: Unknown identifier hnbi', *(f'trace {i}' for i in range(25)),
               'a.lean:3:0: error: Unknown identifier hnbi', 'build failed: error: 1 job']
        self.assertEqual(self.gate(log, passing=['warning: not an error: here']),
                         ['a.lean:3:0: error: Unknown identifier hnbi', 'build failed: error: 1 job', *log[-20:]])

    def test_at_most_40_distinct_error_lines(self):
        errors = [f'm{i}.lean: error: e{i}' for i in range(45)]
        log = [*errors, *errors, 'done']
        self.assertEqual(self.gate(log), [*errors[:40], '… 5 more', *log[-20:]])

    def test_a_log_without_error_lines_prints_only_the_tail(self):
        log = [f'line {i}' for i in range(30)]
        self.assertEqual(self.gate(log), log[-20:])


TREE_CHECK = 'bash scripts/check_tree_clean.sh'
CORE = 'bash scripts/check-core-examples.sh'
AUDIT = 'python3 scripts/check_test_sorry.py --compiled '


def run_events(trace):
    """(kind, threads, command) for each traced stub start and end, in order."""
    events = []
    for line in trace.read_text().splitlines():
        kind, threads, command = line.split(' ', 2)
        events.append((kind, threads, command))
    return events


class ReadOnlyPools(unittest.TestCase):
    def gate(self, args=(), jobs=None, fail=(), kill=(), pause='0.1', batch='1', fail_targets=(), sorry_targets=()):
        """Run the gate on stubs; every command but a build sleeps `pause` s so that pooled jobs overlap.
        Commands in `fail` exit 7; those in `kill` SIGKILL their job shell before it records an exit code.
        A build naming a target in `fail_targets` exits 7; one naming a target in `sorry_targets` logs a
        line that the stubbed per-log sorry scan rejects. `batch` is VERITILE_GATE_BUILD_BATCH."""
        temp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, temp, True)
        stubs, trace = Path(temp, 'bin'), Path(temp, 'trace')
        stubs.mkdir()
        for name in ('python3', 'lake', 'uv', 'bash'):
            script = ['#!/bin/sh', 'case "$*" in',
                      # The interpreter probe, the module helper and the gate's per-log sorry scan are not commands.
                      '  -c*) exit 0 ;;', '  *registered_lean_modules.py*) echo tests.lean.StubProbe; exit 0 ;;',
                      '  "scripts/check_test_sorry.py --test-file "*) exit 0 ;;',
                      '  "scripts/check_test_sorry.py /"*) ! grep -q SORRY-PROBE "$2"; exit ;;', 'esac',
                      f'echo "start ${{LEAN_NUM_THREADS:--}} {name} $*" >>"{trace}"']
            if '--serial-fixed' not in args:
                script += [
                    'if [ "$1" = scripts/prepare_parallel_gate.py ] && [ "$VERITILE_PREPARE_FIXED" = 1 ]; then',
                    '  for d in witnesses fork-tests; do mkdir "$VERITILE_REPLAY_WORKSPACE/$d" || exit 1; done',
                    'fi',
                    f'echo "$PWD {name} $*" >>"{temp}/locations"',
                ]
            script += [f'[ "{name} $*" != "{command}" ] || {{ kill -KILL $PPID; sleep 10; }}' for command in kill]
            script += [f'[ "$1" = build ] || sleep {pause}', f'echo "end - {name} $*" >>"{trace}"']
            script += [f'[ "$1" != build ] || case " $* " in *" {target} "*) echo SORRY-PROBE ;; esac' for target in sorry_targets]
            script += [f'[ "$1" != build ] || case " $* " in *" {target} "*) exit 7 ;; esac' for target in fail_targets]
            script += [f'[ "{name} $*" != "{command}" ] || exit 7' for command in fail]
            (stubs / name).write_text('\n'.join(script) + '\n')
            (stubs / name).chmod(0o755)
        env = dict(os.environ, PATH=f'{stubs}:{os.environ["PATH"]}', TMPDIR=temp, LEAN_NUM_THREADS='12')
        env.pop('VERITILE_GATE_JOBS', None)
        env['VERITILE_GATE_BUILD_BATCH'] = batch
        if jobs:
            env['VERITILE_GATE_JOBS'] = jobs
        gate = [shutil.which('bash'), str(ROOT / 'scripts/local_gate.sh')]
        listed = subprocess.run([*gate, '--list'], cwd=ROOT, env=env, text=True, capture_output=True, check=True)
        result = subprocess.run([*gate, *args], cwd=ROOT, env=env, text=True, capture_output=True, timeout=300)
        reported = [line for line in result.stdout.splitlines() if line.startswith('exit ')]
        self.locations = Path(temp, 'locations')
        return result, listed.stdout.splitlines(), reported, run_events(trace)

    def pools(self, commands):
        """The class-A commands (before the first tree check) and class-B commands (after the last build,
        before the last tree check)."""
        last_build = max(i for i, command in enumerate(commands) if command.startswith('lake build '))
        audit = next(i for i, command in enumerate(commands) if command.startswith(AUDIT))
        return commands[:commands.index(TREE_CHECK)], commands[last_build + 1:audit - 1]

    def overlap(self, events, members):
        """The largest number of `members` running at once, and of all traced commands running at once."""
        running, most, most_all = set(), 0, 0
        for kind, _, command in events:
            (running.add if kind == 'start' else running.discard)(command)
            most = max(most, len(running & members))
            most_all = max(most_all, len(running))
        return most, most_all

    def test_pools_run_concurrently_at_their_places(self):
        result, commands, reported, events = self.gate(args=('--serial-fixed',))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(reported, [f'exit 0  {command}' for command in commands])
        class_a, class_b = self.pools(commands)
        self.assertGreater(len(class_a), 60)
        self.assertGreater(len(class_b), 40)
        order = [command for kind, _, command in events if kind == 'start']
        self.assertEqual(sorted(order), sorted(commands))
        # The default bound is 4 jobs (#1456), for both pools and so for the whole gate.
        self.assertEqual(self.overlap(events, set(class_a)), (4, 4))
        self.assertEqual(self.overlap(events, set(class_b))[0], 4)
        self.assertEqual(self.overlap(events, set(commands))[1], 4)
        at = {}
        for i, (kind, _, command) in enumerate(events):
            at.setdefault((kind, command), i)  # the first tree check
        # Class A ends before the tree check and so before the first build; class B starts after the last build.
        self.assertLess(max(at['end', command] for command in class_a), at['start', TREE_CHECK])
        self.assertLess(at['end', TREE_CHECK], at['start', CORE])
        last_build = max(i for i, (kind, _, command) in enumerate(events)
                         if kind == 'end' and command.startswith('lake build '))
        self.assertGreater(min(at['start', command] for command in class_b), last_build)
        audit = next(i for i, (kind, _, command) in enumerate(events) if command.startswith(AUDIT))
        last_check = max(i for i, (kind, _, command) in enumerate(events) if (kind, command) == ('start', TREE_CHECK))
        self.assertLess(max(at['end', command] for command in class_b), last_check)
        self.assertLess(last_check, audit)
        # Each class-B job gets LEAN_NUM_THREADS / jobs; every other command keeps the gate's own value.
        threads = {command: value for kind, value, command in events if kind == 'start'}
        self.assertEqual({threads[command] for command in class_b}, {'3'})
        self.assertEqual({value for command, value in threads.items() if command not in class_b}, {'12'})

    def test_fixed_overlap_keeps_isolation_budget_and_report_order(self):
        result, commands, reported, events = self.gate(jobs='6', pause='0.07')
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout[-600:])
        self.assertEqual(reported, [f'exit 0  {c}' for c in commands])
        fingerprint = 'python3 scripts/check_frozen_statements.py'
        witness = 'python3 scripts/check_frozen_witnesses.py'
        fork = 'python3 scripts/test_fork_targets.py'
        d2, = [c for c in commands if c.endswith('check_sources.py --elaboration')]
        fixed = {fingerprint, witness, fork, d2}
        starts = [cmd for kind, _, cmd in events if kind == 'start']
        for c in fixed:
            self.assertEqual(starts.count(c), 1, c)
        self.assertEqual(self.overlap(events, fixed), (4, 6))
        self.assertEqual({threads for kind, threads, c in events if kind == 'start' and c in fixed}, {'2'})
        at = {(kind, cmd): i for i, (kind, _, cmd) in enumerate(events)}
        self.assertLess(at['end', 'python3 scripts/prepare_parallel_gate.py'],
                        min(at['start', c] for c in fixed))
        self.assertLess(at['start', 'python3 scripts/check_fork_target.py VeriTileDist --replay'],
                        max(at['end', c] for c in fixed))
        dirs = {cmd: Path(path) for path, cmd in
                (line.split(' ', 1) for line in self.locations.read_text().splitlines())}
        self.assertEqual(dirs[fingerprint], ROOT)
        self.assertEqual(dirs[d2], ROOT)
        for cmd, name in ((fork, 'fork-tests'), (witness, 'witnesses')):
            self.assertEqual(dirs[cmd].name, name)
            self.assertEqual(dirs[cmd].parent.parent, self.locations.parent)
            self.assertFalse(dirs[cmd].exists())

    def test_fixed_failure_keeps_every_verdict(self):
        for failed in ('python3 scripts/test_fork_targets.py', 'python3 scripts/prepare_parallel_gate.py'):
            with self.subTest(failed=failed):
                result, commands, reported, _ = self.gate(
                    args=('--parallel-fixed',), fail=(failed,), pause='0', batch='16')
                self.assertEqual(result.returncode, 1)
                self.assertEqual(reported, [f'exit {7 if c == failed else 0}  {c}' for c in commands])

    def test_one_job_runs_every_command_in_order(self):
        result, commands, reported, events = self.gate(jobs='1', pause='0')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([command for kind, _, command in events if kind == 'start'], commands)
        self.assertEqual(reported, [f'exit 0  {command}' for command in commands])
        self.assertEqual(self.overlap(events, set(commands))[1], 1)

    def test_pooled_failures_and_dead_jobs_fail_the_gate_in_order(self):
        failing = ['python3 scripts/check_workflows.py', 'lake env lean tests/lean/InterpSymbolic.lean']
        dead = ['python3 scripts/check_ledger_summary.py', 'lake env lean tests/lean/TileLangExpr.lean']
        result, commands, reported, _ = self.gate(fail=failing, kill=dead)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        class_a, class_b = self.pools(commands)
        for command in failing + dead:
            self.assertIn(command, class_a if command.startswith('python3') else class_b)
        expected = [f'exit {7 if command in failing else "?" if command in dead else 0}  {command}'
                    for command in commands]
        self.assertEqual(reported, expected)
        self.assertEqual(len([line for line in reported if not line.startswith('exit 0 ')]), 4)

    def test_serial_builds_join_into_lake_calls_of_at_most_16_targets(self):
        failing, sorry = 'tests.lean.InterpSymbolic', 'NanoGPTGELU'
        result, commands, reported, events = self.gate(jobs='1', pause='0', batch='16', fail_targets=[failing],
                                                       sorry_targets=[sorry])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        # One report line per listed command; only the two probed builds fail, each named alone.
        culprits = {f'lake build {failing}': 7, f'lake build {sorry}': 1}
        self.assertEqual(reported, [f'exit {culprits.get(command, 0)}  {command}' for command in commands])
        targets = lambda command: command.split()[2:]
        # Walk the traced calls along the list: a call is either the next command or a join of the next builds.
        i, joins = 0, []
        for call in [command for kind, _, command in events if kind == 'start']:
            if call == commands[i]:
                i += 1
                continue
            j = i
            self.assertTrue(commands[i].startswith('lake build '), call)
            while targets(call) != [t for command in commands[i:j + 1] for t in targets(command)]:
                j += 1
                self.assertTrue(commands[j].startswith('lake build '), call)  # no other command inside a call
            joins.append((i, j, call))
            # A failed call reruns each of its commands alone, so the walk stays at its first command.
            if not any(target in targets(call) for target in (failing, sorry)):
                i = j + 1
        self.assertEqual(i, len(commands))
        self.assertGreater(len(joins), 10)
        for start, end, call in joins:
            self.assertLessEqual(len(targets(call)), 16)
            # Each join is greedy: it ends before a non-build command or before the target cap.
            after = commands[end + 1]
            self.assertTrue(not after.startswith('lake build ') or len(targets(call)) + len(targets(after)) > 16,
                            call)
        for target in (failing, sorry):
            self.assertEqual(len([call for _, _, call in joins if target in targets(call)]), 1, target)

    def test_list_places_each_class(self):
        commands = subprocess.run(['bash', str(ROOT / 'scripts/local_gate.sh'), '--list'], cwd=ROOT,
                                  text=True, capture_output=True, check=True).stdout.splitlines()
        class_a, class_b = self.pools(commands)
        # Class A runs neither Lean nor Lake; class B builds nothing.
        self.assertEqual([command for command in class_a if 'lake' in command.split()], [])
        self.assertEqual([command for command in class_b if command.startswith('lake build')], [])
        self.assertEqual(commands[len(class_a) + 1], CORE)
        direct = [command for command in commands if command.startswith('lake env lean tests/lean/')]
        self.assertEqual(sorted(direct), sorted(command for command in class_b if command.startswith('lake env lean')))
        fork = commands.index('python3 scripts/test_fork_targets.py')
        self.assertEqual(commands[fork + 1], TREE_CHECK)
        self.assertEqual(commands[-2], TREE_CHECK)
        self.assertEqual(commands.count(TREE_CHECK), 3)
        self.assertTrue(commands[-1].startswith(AUDIT))
        self.assertEqual(len(commands), len(set(commands)) + 2)  # only the tree check repeats
        no_lean = subprocess.run(['bash', str(ROOT / 'scripts/local_gate.sh'), '--list', '--no-lean'], cwd=ROOT,
                                 text=True, capture_output=True, check=True).stdout.splitlines()
        self.assertNotIn(TREE_CHECK, no_lean)
        equiv_cmd = 'python3 -B -m unittest discover -s scripts/equiv -p test_*.py'
        v3_build = 'lake build tests.lean.equiv.V3InterpReferences v3-interp-refs'
        self.assertIn(equiv_cmd, no_lean)
        self.assertNotIn(equiv_cmd, class_a)
        self.assertIn(equiv_cmd, class_b)
        self.assertGreater(commands.index(equiv_cmd), commands.index(v3_build))


EQUIV_CMD = 'python3 -B -m unittest discover -s scripts/equiv -p test_*.py'
EQUIV_ARGS = '-B -m unittest discover -s scripts/equiv -p test_*.py'
EQUIV_ELIF_BLOCK = (
    '  elif [[ ${commands[$index]} == "python3 -B -m unittest discover -s scripts/equiv -p test_*.py" ]]; then\n'
    '    if [ "$lean" = 0 ]; then\n'
    '      VERITILE_NO_LEAN=1 ${commands[$index]} >"$log/$index.log" 2>&1\n'
    '    else\n'
    '      VERITILE_REQUIRE_LEAN_BIN=1 ${commands[$index]} >"$log/$index.log" 2>&1\n'
    '    fi\n'
)


class EquivEnv(unittest.TestCase):
    def run_gate(self, gate_script, *, lean):
        """Run `gate_script` with stubbed tools and return (CompletedProcess, traced events)."""
        with tempfile.TemporaryDirectory() as temp:
            stubs, trace = Path(temp, 'bin'), Path(temp, 'trace')
            stubs.mkdir()
            (stubs / 'python3').write_text(
                '#!/bin/sh\n'
                'case "$*" in\n'
                '  -c*) exit 0 ;;\n'
                '  scripts/prepare_parallel_gate.py) mkdir "$VERITILE_REPLAY_WORKSPACE"/witnesses "$VERITILE_REPLAY_WORKSPACE"/fork-tests; exit $? ;;\n'
                '  *registered_lean_modules.py*) echo tests.lean.StubProbe; exit 0 ;;\n'
                '  "scripts/check_test_sorry.py "*) exit 0 ;;\n'
                'esac\n'
                f'if [ "$*" = "{EQUIV_ARGS}" ]; then\n'
                f'  printf "equiv\\t%s\\t%s\\n" "${{VERITILE_NO_LEAN-<unset>}}" '
                f'"${{VERITILE_REQUIRE_LEAN_BIN-<unset>}}" >>"{trace}"\n'
                'fi\n'
                'exit 0\n'
            )
            (stubs / 'lake').write_text(
                '#!/bin/sh\n'
                'if [ "$1" = build ]; then\n'
                '  case " $* " in\n'
                f'    *" v3-interp-refs "*) printf "v3_build_end\\n" >>"{trace}" ;;\n'
                '  esac\n'
                'fi\n'
                'exit 0\n'
            )
            for name in ('uv', 'bash'):
                (stubs / name).write_text('#!/bin/sh\nexit 0\n')
            for name in ('python3', 'lake', 'uv', 'bash'):
                (stubs / name).chmod(0o755)
            env = dict(os.environ, PATH=f'{stubs}:{os.environ["PATH"]}', TMPDIR=temp)
            env.pop('VERITILE_NO_LEAN', None)
            env.pop('VERITILE_REQUIRE_LEAN_BIN', None)
            env.pop('VERITILE_GATE_JOBS', None)
            env.pop('VERITILE_GATE_BUILD_BATCH', None)
            args = [] if lean else ['--no-lean']
            result = subprocess.run([shutil.which('bash'), str(gate_script), *args],
                                    cwd=gate_script.parent.parent, env=env, text=True,
                                    capture_output=True, timeout=180)
            events = []
            if trace.exists():
                for line in trace.read_text().splitlines():
                    events.append(tuple(line.split('\t')))
            return result, events

    def assert_equiv_env(self, gate_script, *, lean):
        """Assert `gate_script` invokes scripts/equiv with the required env (and order on Lean path)."""
        result, events = self.run_gate(gate_script, lean=lean)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        equiv_events = [(i, ev) for i, ev in enumerate(events) if ev[0] == 'equiv']
        self.assertEqual(len(equiv_events), 1, f'expected exactly one {EQUIV_CMD} run, got {events!r}')
        equiv_idx, (_, no_lean, require_lean_bin) = equiv_events[0]
        if lean:
            self.assertEqual(require_lean_bin, '1',
                             f'expected VERITILE_REQUIRE_LEAN_BIN=1 on Lean path, got {require_lean_bin!r}')
            self.assertIn(no_lean, ('<unset>', ''),
                          f'expected VERITILE_NO_LEAN unset/empty on Lean path, got {no_lean!r}')
            v3_indices = [i for i, ev in enumerate(events) if ev[0] == 'v3_build_end']
            self.assertEqual(len(v3_indices), 1, f'expected one v3-interp-refs build, got {events!r}')
            self.assertGreater(equiv_idx, v3_indices[0],
                               f'expected scripts/equiv after v3-interp-refs build, got {events!r}')
        else:
            self.assertEqual(no_lean, '1',
                             f'expected VERITILE_NO_LEAN=1 on --no-lean path, got {no_lean!r}')
            self.assertIn(require_lean_bin, ('<unset>', ''),
                          f'expected VERITILE_REQUIRE_LEAN_BIN unset/empty on --no-lean path, got {require_lean_bin!r}')

    def write_mutated_gate(self, temp, source, target, replacement):
        """Write a mutated copy of local_gate.sh into `temp/scripts/local_gate.sh`."""
        self.assertEqual(source.count(target), 1, f'expected one occurrence of mutation target: {target!r}')
        mutated = Path(temp, 'scripts', 'local_gate.sh')
        mutated.parent.mkdir(parents=True, exist_ok=True)
        mutated.write_text(source.replace(target, replacement, 1))
        mutated.chmod(0o755)
        return mutated

    def test_no_lean_passes_veritile_no_lean(self):
        self.assert_equiv_env(ROOT / 'scripts/local_gate.sh', lean=False)

    def test_lean_path_passes_require_lean_bin_after_v3_build(self):
        self.assert_equiv_env(ROOT / 'scripts/local_gate.sh', lean=True)

    def test_mutation_dropping_equiv_env_fails(self):
        source = (ROOT / 'scripts/local_gate.sh').read_text()
        with tempfile.TemporaryDirectory() as temp:
            no_elif = self.write_mutated_gate(Path(temp, 'no_elif'), source, EQUIV_ELIF_BLOCK, '')
            with self.assertRaisesRegex(AssertionError, 'VERITILE_NO_LEAN=1'):
                self.assert_equiv_env(no_elif, lean=False)
            with self.assertRaisesRegex(AssertionError, 'VERITILE_REQUIRE_LEAN_BIN=1'):
                self.assert_equiv_env(no_elif, lean=True)

            no_no_lean = self.write_mutated_gate(Path(temp, 'no_no_lean'), source, 'VERITILE_NO_LEAN=1 ', '')
            with self.assertRaisesRegex(AssertionError, 'VERITILE_NO_LEAN=1'):
                self.assert_equiv_env(no_no_lean, lean=False)

            no_require = self.write_mutated_gate(
                Path(temp, 'no_require'), source, 'VERITILE_REQUIRE_LEAN_BIN=1 ', ''
            )
            with self.assertRaisesRegex(AssertionError, 'VERITILE_REQUIRE_LEAN_BIN=1'):
                self.assert_equiv_env(no_require, lean=True)


class TreeCheck(unittest.TestCase):
    def test_fails_on_a_changed_added_or_deleted_file(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            git = lambda *args: subprocess.run(['git', '-C', temp, *args], check=True, capture_output=True)
            git('init', '-q')
            (repo / 'scripts').mkdir()
            shutil.copy(ROOT / 'scripts/check_tree_clean.sh', repo / 'scripts')
            (repo / '.gitignore').write_text('/.lake\n')
            (repo / 'a.txt').write_text('a\n')
            git('add', '.')
            git('-c', 'user.name=t', '-c', 'user.email=t@example.invalid', 'commit', '-qm', 'base')
            check = lambda: subprocess.run(['bash', str(repo / 'scripts/check_tree_clean.sh')], cwd=ROOT,
                                           text=True, capture_output=True)
            (repo / '.lake').mkdir()
            (repo / '.lake/x.olean').write_text('')
            self.assertEqual(check().returncode, 0)
            for change, undo in [(lambda: (repo / 'a.txt').write_text('b\n'), lambda: git('checkout', 'a.txt')),
                                 (lambda: (repo / 'new.txt').write_text(''), lambda: (repo / 'new.txt').unlink()),
                                 (lambda: (repo / 'a.txt').unlink(), lambda: git('checkout', 'a.txt'))]:
                change()
                result = check()
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn('txt', result.stdout)
                undo()
                self.assertEqual(check().returncode, 0)


if __name__ == '__main__':
    unittest.main()
