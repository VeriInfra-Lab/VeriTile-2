#!/usr/bin/env python3
"""Require a named, buildable witness for each new signed statement (#834).

A reviewer checks that the instance in the note is non-degenerate. The gate
checks coverage, a tracked source, the declaring module, the declaration kind
its dependency on the claimed statement, and absence of transitive sorryAx. Only signatures already
in the coordinator's census at 1b27e5c27 can receive a reasoned exemption.
Rows on the hard-coded PENDING baseline pass with a report line until their
witness lands; the baseline may only shrink. Rows on the hard-coded SELF_WITNESSED
list, approved by the owner row by row, may record SELF: the gate then checks
that the statement is a closed proposition whose binders all range over finite types.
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

# Signed rows that still owe a witness: started as the 91 uncovered rows of fork/main f5a22f577
# (#834, coordinator decision 2026-12-04). Not exemptions. The list may only shrink:
# delete a row when its witness lands (a listed row with a ledger row fails as stale),
# and a signed row outside the ledger and this list fails, so growth needs a visible diff here.
PENDING = frozenset('''
VeriTile.Dist.AgentProgram.Step.deterministic
VeriTile.Dist.AgentProgram.ofBody_step_noSync
VeriTile.Dist.AllToAllLayout.fixedSize_wellFormed
VeriTile.Dist.AllToAllLayout.receives_iff
VeriTile.Dist.Counter.ge_stable
VeriTile.Dist.Counter.mono
VeriTile.Dist.ReduceOrder.eval_eq_sum_of_covers
VeriTile.Dist.ReduceOrder.eval_eq_sum_of_coversOn
VeriTile.Dist.Scope.covers_mono
VeriTile.Dist.Segment.ofStmts_agent
VeriTile.Dist.Segment.ofStmts_run
VeriTile.Dist.Segment.ofStmts_run_view
VeriTile.Dist.Space.live_of_lifetime_kernel
VeriTile.Dist.Space.not_live_local_of_thread_ended
VeriTile.Dist.Space.not_live_of_cta_ended
VeriTile.Dist.SyncEdge.covers
VeriTile.Dist.SyncEdge.of_complete
VeriTile.Dist.ThreadGuard.existsUnique_runs_tidEq
VeriTile.Dist.TrustAssumption
VeriTile.Dist.TrustAssumptionClass
VeriTile.Dist.accessibleAt_of_symmAt
VeriTile.Dist.accessible_barrier_iff
VeriTile.Dist.accessible_fragment_iff
VeriTile.Dist.accessible_global
VeriTile.Dist.accessible_local_iff
VeriTile.Dist.accessible_shared_iff
VeriTile.Dist.accessible_tmem_iff
VeriTile.Dist.allGatherGemm_apply
VeriTile.Dist.allGatherGemm_eq
VeriTile.Dist.allGather_apply
VeriTile.Dist.allReduce_eq_of_leaves_perm
VeriTile.Dist.allReduce_eq_sum_of_covers
VeriTile.Dist.allToAllV_exists_of_wellFormed
VeriTile.Dist.allToAllV_fixedSize_iff
VeriTile.Dist.allToAllV_recv_eq_of_receives
VeriTile.Dist.allToAll_apply
VeriTile.Dist.allToAll_involutive
VeriTile.Dist.conflict_complete
VeriTile.Dist.conflict_of_atomic_of_shmem
VeriTile.Dist.conflict_of_plain
VeriTile.Dist.gemmReduceScatter_apply
VeriTile.Dist.gemmReduceScatter_eq_sum_of_covers
VeriTile.Dist.gemm_apply
VeriTile.Dist.inFlight_of_initiate
VeriTile.Dist.not_accessibleAt_of_remote_not_symm
VeriTile.Dist.not_syncEdge_of_acquire_gpu
VeriTile.Dist.not_syncEdge_of_plain
VeriTile.Dist.reduceScatter_eq_sum_of_covers
VeriTile.Dist.reduceScatter_twoRanks
VeriTile.Dist.scopeConsistent_crossRankGpu
VeriTile.Dist.slice_sync
VeriTile.Dist.step_comm
VeriTile.Dist.symmAt_eq_some_iff
VeriTile.Dist.symmAt_self
VeriTile.Dist.symmAt_symmAt
VeriTile.Dist.wait_enabled_mono
VeriTile.Equiv.DistEquiv.refl
VeriTile.Equiv.DistEquiv.symm
VeriTile.Equiv.DistEquiv.trans
VeriTile.Equiv.GridEquiv.refl
VeriTile.Equiv.GridEquiv.symm
VeriTile.Equiv.GridEquiv.trans
VeriTile.Equiv.dist_single_rules
VeriTile.Equiv.grid_single_rules
VeriTile.TileLang.Argument
VeriTile.TileLang.Binary
VeriTile.TileLang.Definition
VeriTile.TileLang.Index
VeriTile.TileLang.JitOption
VeriTile.TileLang.LayoutHelper
VeriTile.TileLang.Mode
VeriTile.TileLang.OptionKey
VeriTile.TileLang.Parameter
VeriTile.TileLang.Place
VeriTile.TileLang.Procedure
VeriTile.TileLang.Program
VeriTile.TileLang.Statement
VeriTile.TileLang.Value
VeriTile.TileLang.syntacticCall_tileLang_closed
VeriTile.TileLang.syntacticCall_tileLang_excluded
'''.split())

# Closed concrete instances that witness themselves: owner decision A1 of 2026-12-04
# (decision list br, option (a)), approved row by row. Exact names only, no patterns.
# A row leaves this list when a real witness replaces its SELF ledger row.
SELF_WITNESSED = frozenset('''
VeriTile.Bench.NanoGPT.CrossEntropy.concrete_allIgnored
VeriTile.Bench.NanoGPT.CrossEntropy.wrong_denominator_N_differs
VeriTile.Bench.NanoGPT.CrossEntropy.wrong_ignoreIndex_differs
'''.split())

LEAN = r'''
open Lean Meta

-- Every binder of the statement as written (∀, ∃, fun, Σ, let) must range over a type with a
-- `Finite` instance; definitions the statement mentions are not unfolded. A binder over a `Prop`
-- counts as finite (Mathlib's subsingleton instance), so an implication nested in the statement passes.
private partial def finiteBinders (statement : Name) : Expr → MetaM Unit
  | .forallE n d b _ | .lam n d b _ => do
    finiteBinders statement d
    let some _ ← synthInstance? (← mkAppM `Finite #[d])
      | throwError "{statement}: quantifier {n} ranges over {d}, not a finite type"
    withLocalDeclD n d fun x => finiteBinders statement (b.instantiate1 x)
  | .letE n t v b _ => do
    finiteBinders statement t; finiteBinders statement v
    withLetDecl n t v fun x => finiteBinders statement (b.instantiate1 x)
  | .app f a => do finiteBinders statement f; finiteBinders statement a
  | .mdata _ e | .proj _ _ e => finiteBinders statement e
  | _ => pure ()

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
  for (signedName, moduleName) in selfChecks do
    let name := signedName.toName
    let some (.thmInfo info) := env.find? name
      | throwError "{name}: missing or not a theorem"
    let some index := env.getModuleIdxFor? name | throwError "{name}: no declaring module"
    unless env.header.moduleNames[index.toNat]! == moduleName.toName do
      throwError "{name}: declared in {env.header.moduleNames[index.toNat]!}, listed in {moduleName}"
    if (← collectAxioms name).contains ``sorryAx then
      throwError "{name}: SELF statement depends on sorryAx"
    Elab.Command.liftTermElabM do
      -- whnfCore sees through top-level `let`s and metadata, so `let x := 1; A → B` counts as a premise.
      unless info.levelParams.isEmpty && !(← whnfCore info.type).isForall do
        throwError "{name}: SELF needs a closed statement without parameters or premises"
      finiteBinders name info.type
'''


def check(statements, witnesses, repo=ROOT):
    signed = {r[0] for r in read(statements, STATEMENT_HEADER)[1].values()}
    lines, ledger = read(witnesses, HEADER)
    if next((line for line in lines if line and not line.startswith('#')), '') != '\t'.join(HEADER):
        raise ValueError(f'{witnesses.name}: missing four-column header')
    recorded = {r[0] for r in ledger.values()}
    errors = [f'{s}: missing witness row' for s in sorted(signed - recorded - PENDING)]
    errors.extend(f'{s}: statement is not signed' for s in sorted(recorded - signed))
    errors.extend(f'{s}: stale pending entry, delete it from PENDING' for s in sorted(PENDING & recorded))
    errors.extend(f'{s}: stale pending entry, statement is not signed' for s in sorted(PENDING - signed))
    errors.extend(f'{s}: stale SELF_WITNESSED entry, its ledger row does not record SELF'
                  for s in sorted(SELF_WITNESSED - {r[0] for r in ledger.values() if r[1] == 'SELF'}))
    checks, closed, exempt = set(), set(), 0
    for statement, witness, module, note in ledger.values():
        if not note.strip():
            errors.append(f'{statement}: describe the instance or the exemption')
        if witness == 'EXEMPT':
            if module != '-' or statement not in LEGACY_EXEMPTIBLE:
                errors.append(f'{statement}: an exemption needs a census statement and module -')
            exempt += 1
        elif witness == 'SELF':
            if statement not in SELF_WITNESSED:
                errors.append(f'{statement}: SELF needs an owner-approved row in SELF_WITNESSED')
            elif not all(part.isidentifier() for part in module.split('.')):
                errors.append(f'{statement}: invalid module {module!r}')
            else:
                closed.add((statement, module))
        elif statement == witness:
            errors.append(f'{statement}: cannot witness itself')
        elif not all(part.isidentifier() for part in module.split('.')):
            errors.append(f'{statement}: invalid module {module!r}')
        else:
            checks.add((statement, witness, module))
    if errors:
        raise ValueError('\n'.join(errors))
    modules = sorted({module for _, _, module in checks} | {module for _, module in closed})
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
        program += f'private def witnessChecks : List (String × String × String) := [{pairs}]\n'
        program += ('private def selfChecks : List (String × String) := [' +
                    ', '.join(f'({json.dumps(s, ensure_ascii=False)}, {json.dumps(m)})' for s, m in sorted(closed)) +
                    ']\n' + LEAN)
        with tempfile.TemporaryDirectory(prefix='frozen-witness-') as temp:
            path = Path(temp) / 'Check.lean'
            path.write_text(program)
            subprocess.run(['lake', 'env', 'lean', str(path)], cwd=repo, check=True)
    for statement in sorted(PENDING):
        print(f'[pending] {statement}: signed row still owes a witness (#834)')
    print(f'[ok] {len(signed)-exempt-len(PENDING)-len(closed)} witnessed signed rows and {exempt} reasoned legacy '
          f'exemptions; {len(PENDING)} pending rows owe a witness; {len(closed)} closed rows witness themselves')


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
