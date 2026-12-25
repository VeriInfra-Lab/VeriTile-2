#!/usr/bin/env python3
"""Require a named, buildable witness for each new signed statement (#834).

A reviewer checks that the instance in the note is non-degenerate. The gate
checks coverage, a tracked source, the declaring module, the declaration kind,
its transitive dependency on the claimed statement within repo modules (indirect
use through helper definitions and higher-level theorems is accepted: 27 signed
rows rely on it in the real table; #1215), absence of transitive sorryAx, absence
of unapproved Prop-typed premises or empty data binders (#1182; registered trust
assumptions from `VeriTile/Dist/Assumptions.lean` whose head constant is `opaque` and
that the signed statement itself carries with identical arguments and instances pass
without an exemption, #1251, #1272),
and reports data binders whose types it cannot show inhabited. Only `@[reducible]`
definitions and `let` bindings are unfolded when inspecting witness binders, so
a premise hidden behind a plain `def` is not seen. Only signatures already in
the coordinator's census at 1b27e5c27 can receive a reasoned exemption.
Rows on the hard-coded PENDING baseline pass with a report line until their
witness lands; the baseline may only shrink. Rows on the hard-coded SELF_WITNESSED
list, approved by the owner row by row, may record SELF: the gate then checks
that the statement is a closed proposition whose binders all range over finite types.
Rows on the hard-coded PROP_PREMISE_EXEMPT map, keyed by `(statement, witness theorem)`,
record census-approved witness theorems with legitimate Prop-typed premises and a
reason; `scripts/check_frozen_base.py` enforces that the map may only shrink unless
an owner approval override is passed, and stale entries fail.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types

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
'''.split())

# Closed concrete instances that witness themselves: owner decision A1 of 2026-12-04
# (decision list br, option (a)), approved row by row. Exact names only, no patterns.
# A row leaves this list when a real witness replaces its SELF ledger row.
SELF_WITNESSED = frozenset('''
VeriTile.Bench.NanoGPT.CrossEntropy.concrete_allIgnored
VeriTile.Bench.NanoGPT.CrossEntropy.wrong_denominator_N_differs
VeriTile.Bench.NanoGPT.CrossEntropy.wrong_ignoreIndex_differs
'''.split())

# Witnessed signed rows whose witness theorem legitimately carries a Prop-typed premise
# (census of documents/dist/FrozenWitnesses.tsv for #1182). Exact `(statement, witness theorem)`
# pairs mapped to a non-empty reason; check_frozen_base.py treats this map as shrink-only
# (growth requires owner approval via VERITILE_FROZEN_OVERRIDE), rejects runtime mutation
# forms (#1215), and stale entries fail.
PROP_PREMISE_EXEMPT = types.MappingProxyType({
    ('VeriTile.Dist.AgentProgram.ofBody_steps', 'VeriTile.Tests.SegmentSlicing.cannotSkipCut'):
        'cannotSkipCut is parameterized over any context with cuts ctx = some es.',
    ('VeriTile.Dist.CountingEdge.hb', 'VeriTile.Tests.Counting.counted'):
        'counted is universal over any concrete three-role counting mark history with a producer before a reader.',
    ('VeriTile.Dist.Scope.covers_ne_rank_eq_sys', 'VeriTile.Tests.T05Pilot.Whole.Shadow.remote_pair'):
        'remote_pair is universal over every cross-rank SyncEdge pair in any reachable T05 pilot run.',
    ('VeriTile.Dist.Segment.frame', 'VeriTile.Tests.T05Pilot.hostCopy_frame'):
        'hostCopy_frame is universal over every physical host-copy run and every address outside its write set.',
    ('VeriTile.Dist.threshold_stays_enabled', 'VeriTile.Tests.StorePublication.first_publish_stays_enabled'):
        'first_publish_stays_enabled is universal over any initial DistState whose tail cell starts at 0.',
    ('VeriTile.Equiv.Optimization.Reduction.reorder', 'VeriTile.Equiv.Optimization.Reduction.TwoOutputs.twoOutputReorder'):
        'twoOutputReorder takes the FP32 add_assoc reported-rule validation premise EvidenceValidated.',
    ('VeriTile.Tests.ScopeCheckTutorial01.all_cross_agent_word_pairs', 'VeriTile.Tests.FrozenScopeTutorial01.crossAgentEdges'):
        'crossAgentEdges quantifies over cmp in [.eq, .ge] to cover both wait readings.',
    ('VeriTile.Tests.ScopeCheckTutorial01.appendix_handoffs', 'VeriTile.Tests.FrozenScopeTutorial01.appendixHandoffEdges'):
        'appendixHandoffEdges quantifies over cmp in [.eq, .ge] to cover both wait readings.',
    ('VeriTile.Tests.ScopeCheckTutorial01.original_handoffs', 'VeriTile.Tests.FrozenScopeTutorial01.originalHandoffsUnsynchronized'):
        'originalHandoffsUnsynchronized quantifies over cmp in [.eq, .ge] to cover both wait readings.',
    ('VeriTile.Bench.T04.hostReturn_dispatch_correct', 'VeriTile.Tests.Tutorial04HostReturnGrid.dispatch_3rank_hostReturn'):
        'dispatch_3rank_hostReturn takes the premise orders: per-rank B3(b) same_rank_current_stream_order '
        'on joinUse false d for every d : Fin 3, a registered semantic trust assumption (Admitted and the '
        'opaque ordered). HostReturnGrid.joinUse_admitted proves the Admitted half; ordered is opaque, so '
        'Lean has no closed instance (owner, sign package T04 question S3 (a), 2026-12-10).',
    ('VeriTile.Bench.T04.hostReturn_combine_correct', 'VeriTile.Tests.Tutorial04HostReturnGrid.combine_and_roundtrip_3rank_hostReturn'):
        'combine_and_roundtrip_3rank_hostReturn takes the premises ordersD and ordersC: per-rank B3(b) '
        'same_rank_current_stream_order on joinUse false d and joinUse true d for every d : Fin 3, a '
        'registered semantic trust assumption (Admitted and the opaque ordered). '
        'HostReturnGrid.joinUse_admitted proves the Admitted half; ordered is opaque, so Lean has no '
        'closed instance (owner, sign package T04 question S3 (a), 2026-12-10).',
    ('VeriTile.Bench.MoeAllToAllSingle2D.single_call_correct', 'VeriTile.Tests.D1AllToAllSingle2D.single_call_3rank_ownRank_client'):
        'single_call_3rank_ownRank_client takes the premise hOrder: per-rank B3(b) '
        'same_rank_current_stream_order on HostBarrier.midStreamUse r for every r : Fin 3, a registered '
        'semantic trust assumption (Admitted and the opaque ordered). '
        'VeriTile.Tests.D1AllToAllSingle2D.midStreamUse_checked proves the Admitted half; ordered is opaque, '
        'so Lean has no closed instance (owner, sign package D1 question S2 (a), 2026-12-10).',
    ('VeriTile.Bench.T06.ShardBarrierAdmitted.delivery_hb_reader_runAdmitted', 'VeriTile.Tests.T06ShardBarrierAdmitted.two_by_three_completed_hb_runAdmitted'):
        'two_by_three_completed_hb_runAdmitted takes the premise joins: B3(b) same_rank_stream_join_order '
        'on every join use of ShardBarrier.world 0, a registered semantic trust assumption (Admitted and the '
        'opaque ordered). VeriTile.Tests.T06ShardBarrierAdmitted.t06_shard_world_joins_checked proves the '
        'Admitted half; ordered is opaque, so Lean has no closed instance (owner, #1434 Route 1, 2026-12-11).',
    ('VeriTile.Bench.T06.Nodes.Grid.whole_grid_reachable_admission', 'VeriTile.Tests.T06Nodes.three_six_ranks_admission'):
        'three_six_ranks_admission takes the premises order3 and order6: B3(b) same_rank_stream_join_order '
        'on every join use of Nodes.Grid.world 3 L for L = 1 and L = 2, a registered semantic trust assumption '
        '(Admitted and the opaque ordered). VeriTile.Tests.T06Nodes.world_joins_admitted proves the Admitted '
        'half; ordered is opaque, so Lean has no closed instance (owner list 43 item 7 and list 44 item 8, 2026-12-17).',
    ('VeriTile.Bench.T06.Nodes.Grid.whole_grid_ordered_admission', 'VeriTile.Tests.T06OrderedJoin.three_and_four'):
        'three_and_four takes the premises h3 and h4: StreamJoinOrder.ordered, the opaque order half of B3(b) '
        'same_rank_stream_join_order, on every join use of Nodes.Grid.world N 1 false 2 3 for N = 3 and N = 4. '
        'The exemption covers only that B3(b) order premise. VeriTile.Bench.T06.Nodes.Grid.world_join_admission '
        'proves the Admitted half for every N and L; ordered is opaque, so Lean has no closed instance '
        '(owner list 46 item 1, option (a), basis list 43 item 7, 2026-12-18).',
    ('VeriTile.Bench.T08.K20Repaired.k20_repaired_full_s7', 'VeriTile.Bench.T08.K20Repaired.k20_repaired_nonvacuity_witness'):
        'k20_repaired_nonvacuity_witness takes the premise order: StreamJoinOrder.ordered, the opaque order half of B3(b) '
        'same_rank_stream_join_order, on every join use of Nodes.Grid.world 2 2 false 1 1 (the T06 Nodes host joins '
        'T06:424, T06:390, T06:346 and T06:376), exactly the order premise of k20_repaired_full_s7 at that instance. '
        'The exemption covers only that B3(b) order premise. VeriTile.Bench.T06.Nodes.Grid.world_join_admission '
        'proves the Admitted half for every N and L; ordered is opaque, so Lean has no closed instance '
        '(owner list 80 item 9 (2), approved as for row 395, 2026-12-24).',
    ('VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_handoff_launch', 'VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.demo_routing_stream_handoff'):
        'demo_routing_stream_handoff takes the premises order12 and order23: B3(b) same_rank_current_stream_order, a '
        'registered semantic trust assumption (Admitted and the opaque ordered), on the two K1 to K2 uses '
        'use12 and the K2 to consumer uses use23 of demoCfg. use12_admitted and use23_admitted prove the '
        'Admitted half. CurrentStreamOrder.ordered is an opaque predicate, a B3(b) named premise, with no '
        'closed instance under the current interface (owner list 63 item 2, 2026-12-21).',
    ('VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.routing_stream_handoff_discharges_consumer_launch', 'VeriTile.Bench.MoeAGGroupGemm.StreamHandoff.demo_routing_stream_discharges_consumer_launch'):
        'demo_routing_stream_discharges_consumer_launch takes the premises order12 and order23: B3(b) same_rank_current_stream_order, a '
        'registered semantic trust assumption (Admitted and the opaque ordered), on the two K1 to K2 uses '
        'use12 and the K2 to consumer uses use23 of demoCfg. use12_admitted and use23_admitted prove the '
        'Admitted half. CurrentStreamOrder.ordered is an opaque predicate, a B3(b) named premise, with no '
        'closed instance under the current interface (owner list 63 item 2, 2026-12-21).',
})

LEAN = r'''
open Lean Meta

-- Extract closed top-level Prop binder domains whose head constant is a built-in
-- registered trust assumption (`VeriTile/Dist/Assumptions.lean`). Unfolds only `let`
-- and `@[reducible]` definitions, matching `inspectWitnessBinders`.
private partial def collectRegisteredTrustPremises (registered : List Name) (e : Expr) :
    MetaM (List Expr) := do
  let e ← withTransparency .reducible (whnf e)
  match e with
  | .forallE n d b _ => do
    let mut found : List Expr := []
    if (← Meta.isProp d) then
      let dRed ← withTransparency .reducible (whnf d)
      if !dRed.hasFVar then
        if let some fn := dRed.getAppFn.constName? then
          if registered.contains fn then
            found := [dRed]
    let rest ← withLocalDeclD n d fun x =>
      collectRegisteredTrustPremises registered (b.instantiate1 x)
    pure (found ++ rest)
  | _ => pure []

-- Strict match for two closed registered trust-assumption premises:
-- same head constant and universe levels, same arity, and every argument
-- (including typeclass instances) definitionally equal at `.reducible` transparency
-- (never unfolding plain `def`s).
private def sameTrustPremise (a b : Expr) : MetaM Bool := do
  if a.hasFVar || b.hasFVar then return Bool.false
  let fnA := a.getAppFn
  let fnB := b.getAppFn
  let argsA := a.getAppArgs
  let argsB := b.getAppArgs
  if fnA != fnB || argsA.size != argsB.size then
    return Bool.false
  for i in [:argsA.size] do
    unless ← withTransparency .reducible (isDefEq argsA[i]! argsB[i]!) do
      return Bool.false
  return Bool.true

private def isSharedRegisteredTrust (registered : List Name) (stmtTrust : List Expr) (d : Expr) :
    MetaM Bool := do
  let dRed ← withTransparency .reducible (whnf d)
  if dRed.hasFVar then return Bool.false
  let some fn := dRed.getAppFn.constName? | return Bool.false
  unless registered.contains fn do return Bool.false
  -- A registered plain `def` can be provable for some arguments, so only an `opaque` head passes (#1272).
  let .opaqueInfo _ ← getConstInfo fn | return Bool.false
  for s in stmtTrust do
    if ← sameTrustPremise dRed s then
      return Bool.true
  return Bool.false

-- Inspect top-level binders of a witness theorem type (unfolding `let` and `@[reducible]`
-- abbreviations only; plain `def`s and `Not`/`Ne` are not unfolded, so a premise hidden
-- behind a plain `def` is not seen). Returns:
-- (unapproved Prop-typed premises, shared registered trust-assumption premises,
-- Empty/PEmpty data binders, data binders without a synthesized `Nonempty` or `Inhabited` instance).
private partial def inspectWitnessBinders (registered : List Name) (stmtTrust : List Expr) (e : Expr) :
    MetaM (List String × List String × List String × List String) := do
  let e ← withTransparency .reducible (whnf e)
  match e with
  | .forallE n d b _ => do
    let isP ← Meta.isProp d
    let tyStr := toString (← ppExpr d)
    let entry := s!"{n} : {tyStr}"
    let mut isSharedTrust := Bool.false
    let mut isEmptyType := Bool.false
    let mut isInhab := Bool.true
    if isP then
      isSharedTrust ← isSharedRegisteredTrust registered stmtTrust d
    else
      let dRed ← withTransparency .reducible (whnf d)
      if dRed.isConstOf ``Empty || dRed.isConstOf ``PEmpty then
        isEmptyType := Bool.true
      else
        isInhab ← try
          let hasNonempty := (← synthInstance? (← mkAppM ``Nonempty #[d])).isSome
          let hasInhab := (← synthInstance? (← mkAppM ``Inhabited #[d])).isSome
          pure (hasNonempty || hasInhab)
        catch _ => pure Bool.false
    let (ps, ts, es, ds) ← withLocalDeclD n d fun x =>
      inspectWitnessBinders registered stmtTrust (b.instantiate1 x)
    if isP then
      if isSharedTrust then
        pure (ps, entry :: ts, es, ds)
      else
        pure (entry :: ps, ts, es, ds)
    else if isEmptyType then
      pure (ps, ts, entry :: es, ds)
    else if !isInhab then
      pure (ps, ts, es, entry :: ds)
    else
      pure (ps, ts, es, ds)
  | _ => pure ([], [], [], [])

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
    let some (.thmInfo info) := env.find? name
      | throwError "{name}: missing or not a theorem"
    let some index := env.getModuleIdxFor? name | throwError "{name}: no declaring module"
    let owner := env.header.moduleNames[index.toNat]!
    unless owner == moduleName.toName do
      throwError "{name}: declared in {owner}, listed in {moduleName}"
    if (← collectAxioms name).contains ``sorryAx then
      throwError "{name}: witness depends on sorryAx"
    unless usesStatement env signedName.toName owner [name] {} do
      throwError "{name}: compiled witness does not use {signedName}"
    let some signedInfo := env.find? signedName.toName
      | throwError "{signedName}: signed statement missing from environment"
    Elab.Command.liftTermElabM do
      let stmtTrust ← collectRegisteredTrustPremises registeredTrustAssumptions signedInfo.type
      let (propPremises, sharedTrust, emptyBinders, unprovedData) ←
        inspectWitnessBinders registeredTrustAssumptions stmtTrust info.type
      unless emptyBinders.isEmpty do
        throwError "{signedName}: witness {name} binds empty type(s): {String.intercalate ", " emptyBinders}"
      unless sharedTrust.isEmpty do
        IO.println s!"[trust-premise] {signedName} ({name}): shared registered trust assumption(s): {String.intercalate "; " sharedTrust}"
      match propPremiseAllowed.lookup (signedName, theoremName) with
      | none =>
        unless propPremises.isEmpty do
          throwError "{signedName}: witness {name} has Prop-typed premise(s): {String.intercalate "; " propPremises}; add a closed instance or list ({signedName}, {theoremName}) in PROP_PREMISE_EXEMPT with a reason"
      | some reason =>
        if propPremises.isEmpty then
          throwError "{signedName}: stale PROP_PREMISE_EXEMPT entry, witness {name} has no Prop-typed premise"
        else
          IO.println s!"[prop-premise] {signedName} ({name}): {reason}"
      unless unprovedData.isEmpty do
        IO.println s!"[data-binder] {signedName} ({name}): cannot show inhabited: {String.intercalate ", " unprovedData}"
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


def ordered_replays(output):
    """Sort Lake replay jobs by module, keeping diagnostics within their original block."""
    blocks = re.split(rb'(?m)(?=^(?:\S+ \[\d+/\d+\] |Build completed successfully |All targets up-to-date ))',
                      output)
    replays = {}
    for index, block in enumerate(blocks):
        match = re.match(rb'\S+ \[\d+/\d+\] (?:\(Optional\) )?Replayed (\S+)', block)
        if match:
            replays[index] = match[1]
    ordered = [blocks[i] for i in sorted(replays, key=replays.get)]
    for index, block in zip(replays, ordered):
        blocks[index] = block
    return b''.join(blocks)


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
    witnessed = {(r[0], r[1]) for r in ledger.values() if r[0] in signed and r[1] not in ('EXEMPT', 'SELF')}
    errors.extend(f'{s} ({w}): stale PROP_PREMISE_EXEMPT entry, row is not a witnessed signed statement with that witness'
                  for s, w in sorted(set(PROP_PREMISE_EXEMPT) - witnessed))
    errors.extend(f'{s} ({w}): PROP_PREMISE_EXEMPT entry needs a reason'
                  for (s, w), reason in sorted(PROP_PREMISE_EXEMPT.items()) if not reason.strip())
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
    has_assumptions = (repo / 'VeriTile/Dist/Assumptions.lean').is_file()
    modules = sorted({module for _, _, module in checks} | {module for _, module in closed}
                     | ({'VeriTile.Dist.Assumptions'} if has_assumptions else set()))
    if modules:
        sources = [module.replace('.', '/') + '.lean' for module in modules]
        tracked = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', 'HEAD', '--', *sources],
                                          cwd=repo, text=True).splitlines()
        missing = sorted(set(sources) - set(tracked))
        if missing:
            raise ValueError('witness module sources missing from HEAD: ' + ', '.join(missing))
        build = subprocess.run(['lake', 'build', *modules], cwd=repo, stdout=subprocess.PIPE)
        sys.stdout.buffer.write(build.stdout if build.returncode else ordered_replays(build.stdout))
        sys.stdout.buffer.flush()
        build.check_returncode()
        # Use Lean string literals for names; only validated module identifiers enter imports.
        pairs = ', '.join('(' + ', '.join(json.dumps(field, ensure_ascii=False) for field in row) + ')'
                          for row in sorted(checks))
        program = 'import Lean\n' + ''.join(f'import {module}\n' for module in modules)
        if has_assumptions:
            program += ('private def registeredTrustAssumptions : List Lean.Name := '
                        '(VeriTile.Dist.TrustAssumptions.builtinTrustAssumptionDeclarations.map Prod.fst).toList\n')
        else:
            program += 'private def registeredTrustAssumptions : List Lean.Name := []\n'
        program += f'private def witnessChecks : List (String × String × String) := [{pairs}]\n'
        program += ('private def propPremiseAllowed : List ((String × String) × String) := [' +
                    ', '.join(f'(({json.dumps(s, ensure_ascii=False)}, {json.dumps(w, ensure_ascii=False)}), '
                              f'{json.dumps(r, ensure_ascii=False)})'
                              for (s, w), r in sorted(PROP_PREMISE_EXEMPT.items())) +
                    ']\n')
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
