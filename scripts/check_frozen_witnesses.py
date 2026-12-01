#!/usr/bin/env python3
"""Require a named, buildable witness for each new signed statement (#834).

A reviewer checks that the instance in the note is non-degenerate. The gate
checks coverage, a tracked source, the declaring module, the declaration kind
its dependency on the claimed statement, and absence of transitive sorryAx. Only signatures already
in the coordinator's census at 1b27e5c27 can receive a reasoned exemption.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from check_frozen_statements import ROOT, STATEMENTS, STATEMENT_HEADER, read

WITNESSES = ROOT / 'documents/dist/FrozenWitnesses.tsv'
HEADER = ['statement', 'witness theorem', 'module', 'note']
# Eligibility is fixed independently of the editable ledger, including in a
# shallow checkout. The live exemptions and reasons are kept in the TSV.
LEGACY_EXEMPTIBLE = {
    'VeriTile.Dist.SyncEdge.shmem_ownRank',
    'VeriTile.Interp.bridge_exec',
    'VeriTile.Interp.interp_eq_structural_exec',
}

LEAN = r'''
open Lean

private partial def usesStatement (env : Environment) (target owner : Name) :
    List Name → NameSet → Bool
  | [], _ => Bool.false
  | n :: rest, seen =>
    if n == target then Bool.true else
    if seen.contains n then usesStatement env target owner rest seen else
    let seen := seen.insert n
    match env.getModuleIdxFor? n, env.find? n with
    | some idx, some info =>
      let root := env.header.moduleNames[idx.toNat]!.getRoot
      if root == owner.getRoot || root == `VeriTile || root == `tests || root == `bench then
        let used := info.type.getUsedConstants ++
          ((info.value? (allowOpaque := Bool.true)).map (·.getUsedConstants)).getD #[]
        usesStatement env target owner (used.toList ++ rest) seen
      else usesStatement env target owner rest seen
    | _, _ => usesStatement env target owner rest seen

run_cmd do
  let env ← getEnv
  for (signedName, theoremName, moduleName) in witnessChecks do
    let name := theoremName.toName
    let some (.thmInfo _) := env.find? name
      | throwError "{name}: missing or not a theorem"
    let some index := env.getModuleIdxFor? name | throwError "{name}: no declaring module"
    let owner := env.header.moduleNames[index.toNat]!
    unless owner == moduleName.toName do
      throwError "{name}: declared in {owner}, listed in {moduleName}"
    if (← collectAxioms name).contains ``sorryAx then
      throwError "{name}: witness depends on sorryAx"
    unless usesStatement env signedName.toName owner [name] {} do
      throwError "{name}: compiled witness does not use {signedName}"
'''


def check(statements, witnesses, repo=ROOT):
    signed = {r[0] for r in read(statements, STATEMENT_HEADER)[1].values()}
    lines, ledger = read(witnesses, HEADER)
    if next((line for line in lines if line and not line.startswith('#')), '') != '\t'.join(HEADER):
        raise ValueError(f'{witnesses.name}: missing four-column header')
    recorded = {r[0] for r in ledger.values()}
    errors = [f'{s}: missing witness row' for s in sorted(signed - recorded)]
    errors.extend(f'{s}: statement is not signed' for s in sorted(recorded - signed))
    checks, exempt = set(), 0
    for statement, witness, module, note in ledger.values():
        if not note.strip():
            errors.append(f'{statement}: describe the instance or the exemption')
        if witness == 'EXEMPT':
            if module != '-' or statement not in LEGACY_EXEMPTIBLE:
                errors.append(f'{statement}: an exemption needs a census statement and module -')
            exempt += 1
        elif statement == witness:
            errors.append(f'{statement}: cannot witness itself')
        elif not all(part.isidentifier() for part in module.split('.')):
            errors.append(f'{statement}: invalid module {module!r}')
        else:
            checks.add((statement, witness, module))
    if errors:
        raise ValueError('\n'.join(errors))
    modules = sorted({module for _, _, module in checks})
    if modules:
        sources = [module.replace('.', '/') + '.lean' for module in modules]
        tracked = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', 'HEAD', '--', *sources],
                                          cwd=repo, text=True).splitlines()
        missing = sorted(set(sources) - set(tracked))
        if missing:
            raise ValueError('witness module sources missing from HEAD: ' + ', '.join(missing))
        subprocess.run(['lake', 'build', *modules], cwd=repo, check=True)
        # Use Lean string literals for names; only validated module identifiers enter imports.
        pairs = ', '.join('(' + ', '.join(json.dumps(field, ensure_ascii=False) for field in row) + ')'
                          for row in sorted(checks))
        program = 'import Lean\n' + ''.join(f'import {module}\n' for module in modules)
        program += f'private def witnessChecks : List (String × String × String) := [{pairs}]\n' + LEAN
        with tempfile.TemporaryDirectory(prefix='veritile-witness-') as temp:
            path = Path(temp) / 'Check.lean'
            path.write_text(program)
            subprocess.run(['lake', 'env', 'lean', str(path)], cwd=repo, check=True)
    print(f'[ok] {len(signed)-exempt} witnessed signed rows and {exempt} reasoned legacy exemptions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--statements', type=Path, default=STATEMENTS)
    parser.add_argument('--witnesses', type=Path, default=WITNESSES)
    args = parser.parse_args()
    check(args.statements, args.witnesses)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        raise SystemExit(1)
