# Staging

`VeriTile/Staging/` holds statements that are not proved yet. It is the lake
target `VeriTileStaging`, the only fork target in which `sorry` is allowed.

## Rules

- A freeze ticket puts its interface and statements here, under
  `VeriTile/Staging/{Dist,TileLang,Interp,Equiv}/`, with `sorry` in place of the proofs.
- Declare each statement, and each definition it mentions, in its final
  namespace and under its final name. Fingerprints are computed from names and
  elaborated terms, so a stub and its later replacement are recognised as the
  same declaration only if the name is kept.
- A module that keeps a `sorry` gets one line with the reason in
  [`scripts/sorry-module-allowlist.txt`](../../scripts/sorry-module-allowlist.txt);
  `scripts/local_gate.sh` fails on a `sorry` warning of any other file. The
  ticket that deletes the module's last stub removes its line. A line whose
  file no longer exists fails the gate.
- A statement that the user has not signed yet says so in its docstring
  (`UNSIGNED`). A signed statement gets one row in
  [`documents/dist/FrozenStatements.tsv`](../../documents/dist/FrozenStatements.tsv).
- The ticket that proves a statement moves it to its main target and deletes
  the stub in the same change, then updates the `module` column of its row.
  The fingerprint stays as recorded.
- No module of `VeriTileDist`, `VeriTileTileLang`, `VeriTileInterp` or
  `VeriTileEquiv` imports a module from here, directly or through another module.

## Targets and gates

| Target | Sources | `sorry` | CI workflow (one job) |
| --- | --- | --- | --- |
| `VeriTileDist` | `VeriTile/Dist.lean`, `VeriTile/Dist/` | rejected | `.github/workflows/targets.yml` |
| `VeriTileTileLang` | `VeriTile/TileLang.lean`, `VeriTile/TileLang/` | rejected | `.github/workflows/targets.yml` |
| `VeriTileInterp` | `VeriTile/Interp.lean`, `VeriTile/Interp/` | rejected | `.github/workflows/targets.yml` |
| `VeriTileEquiv` | `VeriTile/Equiv.lean`, `VeriTile/Equiv/` | rejected | `.github/workflows/targets.yml` |
| `VeriTileStaging` | `VeriTile/Staging/` | allowed | `.github/workflows/targets.yml` |

Run the same gates locally from the repository root:

```sh
python3 scripts/check_fork_target.py VeriTileDist            # build; no sorry, staging import or new axiom
python3 scripts/check_fork_target.py VeriTileDist --replay   # also comparator and trust gates (Linux judge host)
python3 scripts/check_fork_target.py VeriTileStaging         # build only
python3 scripts/check_frozen_statements.py                   # signed statements and the definitions under them are unchanged
python3 scripts/check_frozen_base.py                         # no row recorded on main was deleted or changed
python3 scripts/test_fork_targets.py                         # the gates reject deliberate violations
```

`check_frozen_statements.py` fingerprints each signed statement in its own Lean process, up to 32 at once (fewer on a host with fewer CPUs). `--jobs N` sets that number; `--jobs 1` runs the single serial program. The report and the exit code do not depend on it.

`--replay` builds all wrapper modules in one Lake run and then runs the comparators in parallel: 8 at a time by default, set `VERITILE_REPLAY_JOBS` to change it. It reports every failing file. `scripts/local_gate.sh` takes one judge snapshot per gate and shares it across the four `--replay` commands through `VERITILE_REPLAY_WORKSPACE`. The snapshot is a copy of the project including `.lake` (about 18 GB) in the temporary directory, so point `TMPDIR` at a disk with room. The gate runs the four replays, and later `check_frozen_statements.py` beside `test_fork_targets.py` and the FP Python suite (`scripts/test_fp_*.py`), as concurrent jobs: at most `VERITILE_GATE_JOBS` (default 3) at once, so by default the fourth replay waits for a free slot. 1 runs every command in order; any value other than an integer from 1 to 64 is an error (exit 2), and so are forms such as `03` and `+3`. It still prints the exit lines in command order, and `exit ?` for a job that died before recording its exit code; such a job's own guard sends TERM to the job's process group within about a second, so its command, if still running, stops, and the gate waits up to 5 s for that group before the next command starts. The gate itself never signals a job that may have ended, since its process group ID could belong to another process by then. On TERM, or on INT under job control, the gate sends INT to its running jobs, so Python cleanups run, and TERM to what is left 5 s later. A gate started in the background without job control ignores INT entirely, so only TERM stops it, and the replays, which then also ignore INT, take up to the full 5 s. If the gate is killed with SIGKILL, its jobs stop within a second, also while the killed gate waits to be reaped, but the snapshot stays in the temporary directory. A command that ignores TERM survives either stop, and nothing stops a command whose guard was killed with SIGKILL together with its job shell.

## Signing a statement

Add a row `statement<TAB>module<TAB>-<TAB>date, ticket and who signed` to
`documents/dist/FrozenStatements.tsv`, then run
`python3 scripts/check_frozen_statements.py --fill`. It records two things and
never replaces a fingerprint that is already recorded:

- in `FrozenStatements.tsv`, the fingerprint of the elaborated statement, up to
  the names of bound variables;
- in `documents/dist/FrozenDefinitions.tsv`, one fingerprint for every constant
  of this repository that the statement depends on: its kind, its type and,
  for a definition, its body. The search follows types, definition bodies and
  constructors, not proofs, and stops at Lean core and Mathlib. Constants that
  Lean generates (matchers, sparse eliminators, and `_proof_N`/`_aux_N`
  theorems) take no row: a row that references one hashes its content instead
  of its name (its full content for a matcher or sparse eliminator, its type for
  a theorem), so renumbering or moving them changes no row. A private constant
  is recorded as `_private._.0.<name>`, without its module; two different
  private constants with one name fail the check.

## When the check fails

- **A statement changed.** A signed statement is edited only with a new
  signature: restore it, or change its row by hand after the user signs again.
- **A definition changed, appeared or is no longer needed.** The message names
  the definition and the signed statements it affects. The statements read the
  same but may no longer say the same thing. This is expected when a stub of a
  freeze ticket gets its real definition and when an upstream merge changes
  the semantics; it is a defect when a definition was bent to make a proof go
  through. After review, run
  `python3 scripts/check_frozen_statements.py --accept-definitions`; the diff
  of `FrozenDefinitions.tsv` then lists exactly the definitions that were
  accepted.
- **A statement is signed again together with a definition it rests on.** Mark
  its fingerprint `-` and run the check with `--fill --accept-definitions` in
  one run; each flag alone refuses while the other table still differs.

## Rows recorded on main

`--fill` and `--accept-definitions` rewrite the tables of the branch they run
on, so `check_frozen_statements.py` alone cannot tell a reviewed sign-off from
an author accepting their own change. `scripts/check_frozen_base.py` reads
both tables at their fixed paths under `documents/dist/`, at
`git merge-base HEAD <main>` and in the working tree. `<main>` is `--main`,
else `fork/main`, else `origin/main`; without one, or without a merge base,
the check fails. It also fails when a table or a directory on its path is a
symbolic link, and when a row recorded at the merge base was deleted or its
fingerprint or `signed` text changed.

A statement whose fingerprint and `signed` text are unchanged may change only
its module, to one outside `VeriTile.Staging`, as when a proved statement
moves to its main target. The check prints it as `[moved]`, and the
fingerprint check above verifies that the new module declares it. A move back
into staging fails. New rows pass; the fingerprint check above accepts them
only with `-` or with the computed fingerprint.

`scripts/local_gate.sh` unsets `VERITILE_FROZEN_OVERRIDE`, so its base-check
line fails on a branch that deletes or changes a recorded row. For a sign-off
or re-sign batch the coordinator names the rows it changes, and only those,
in a separate run:

```sh
VERITILE_FROZEN_OVERRIDE=VeriTile.Dist.foo,VeriTile.Dist.Bar python3 scripts/check_frozen_base.py
```

Names are first-column entries of either table; every named row must actually
differ. Whenever the variable is set, the check prints `[override]` with its
value and with each overridden row.
