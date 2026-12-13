#!/usr/bin/env python3
"""Check that signed statements still say what they said at sign-off.

Two tables under documents/dist/ record two fingerprints.

FrozenStatements.tsv has one row per signed declaration. Its fingerprint is
the SHA-256 of the elaborated statement (the declaration's type: every
constant, universe level, implicit argument and coercion), up to the names of
bound variables. For a signed inductive or structure, the fingerprint also
records parameter/index counts, binder annotations and ordered constructors.
A class marker records when the signed type or a structure ancestor is a class.
For a structure it also records its own and ancestor field/projection names
and the effective field-default auxiliary names. This digest survives a move
from staging to the main target under the same declaration name. The module
column must name the new owner.

Generated theorem auxiliaries, matchers and sparse eliminators are fingerprinted
by content inside the rows that reference them. Ordered universe parameters
participate in those content hashes. Other private names retain their suffix
with a fixed module marker. Each fingerprint program resolves these references
on its own; a definition that two programs give different digests fails.

FrozenDefinitions.tsv has one row per remaining project constant that a signed statement
depends on: every constant the statement mentions, and every constant those
mention in their types, definition bodies and constructors, as far as they are
declared in this repository (Lean core and Mathlib are pinned by the
toolchain and the manifest). A directly signed transparent definition or
inductive type is itself a root; a signed structure adds ancestor structures,
field/parent projections and effective default-value definitions. Defaults
are elaboration-time values, but changing one changes the elaboration of
structure literals. Directly signed opaque, partial or axiom declarations
are rejected: we do not certify a definition body that is unavailable or
not transparent (including a partial definition's unsafe implementation).
The per-constant fingerprint still covers kind, type and a definition's body;
opaque dependencies of a theorem retain the previous type-only treatment.
Theorems start only at their types as before; proofs are not followed.

A changed statement always fails. A changed, new or no longer needed
definition fails too, and names the signed statements it affects, because it
changes what those statements say without touching their text.

`--fill` records statements whose fingerprint is `-`, and definitions that are
not recorded yet. It never replaces a recorded fingerprint.
`--accept-definitions` rewrites FrozenDefinitions.tsv to the current state:
the reviewed, deliberate way to accept a definition that changed or was
filled in after the freeze.
Re-signing a statement whose definitions changed with it needs both flags in
one run: each alone refuses while the other table still differs.

The fingerprints are read from the .olean files that `lake build` leaves.
Lake trusts its .trace record, so an interrupted or concurrent build can
leave an .olean of other source text that Lake still takes as current (#798).
The check therefore fails unless the .olean of every imported project module
(the statement modules and everything they import from this repository) is
the output its trace records and did not change while it was read, and the
statement modules are still up to date, which Lake decides over all their
imports.

Neither flag can change a row recorded on the main branch unnoticed:
check_frozen_base.py rejects a deleted or changed row unless the coordinator's
sign-off names it in VERITILE_FROZEN_OVERRIDE.

On a hosted runner, VERITILE_HOSTED_SKIP names the skip list
(scripts/ci-hosted-skip.txt): modules that need more memory than the runner
has. Every signed module that is or imports a listed module is left out and
printed, with its statements, as skipped on hosted and checked locally; they
never count as passed. Recorded definitions that no checked statement reaches
are skipped the same way and printed by name. The variable is refused outside
GitHub Actions (GITHUB_ACTIONS=true), so a local gate never skips anything;
neither flag runs with a skip list, and a list that leaves no statement to
check fails. check_frozen_base.py lets the list only shrink unless the
coordinator's override names a new module as hosted-skip:<module>.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STATEMENTS = ROOT / 'documents/dist/FrozenStatements.tsv'
DEFINITIONS = ROOT / 'documents/dist/FrozenDefinitions.tsv'
STATEMENT_HEADER = ['statement', 'module', 'sha256', 'signed']
DEFINITION_HEADER = ['definition', 'sha256']
HEADER_TOKEN = re.compile(r'--[^\n]*|/-|\s+|(?:(?!--|/-)\S)+')
HOSTED_SKIP = 'scripts/ci-hosted-skip.txt'  # the only list check_frozen_base.py guards

LEAN = r'''
open Lean Elab Command

-- An eligible reference travels through String.quote inside interface metadata.
-- This character survives quoting. Escape it in literal text before inserting
-- numbered references. The legacy capture used for the #48 replay stays raw.
private abbrev FrozenRefs := Option (NameMap Nat)

private def frozenLiteral (refs : FrozenRefs) (s : String) : String :=
  if refs.isSome then s.replace "\uE000" "\uE000;" else s

private def frozenName (refs : FrozenRefs) (n : Name) : String :=
  match refs.bind (·.find? n) with
  | some i => "\uE000" ++ toString i ++ ";"
  | none => frozenLiteral refs n.toString

private partial def frozenSer (refs : FrozenRefs) : Expr → String
  | .bvar i => s!"#{i}"
  | .sort l => s!"(S {frozenLiteral refs (toString l)})"
  | .const n ls => s!"(C {frozenName refs n} {frozenLiteral refs (toString ls)})"
  | e@(.app f a) =>
    if e.getAppFn.isConstOf ``sorryAx then "(sorry)" else s!"(A {frozenSer refs f} {frozenSer refs a})"
  | .lam _ t b _ => s!"(L {frozenSer refs t} {frozenSer refs b})"
  | .forallE _ t b _ => s!"(P {frozenSer refs t} {frozenSer refs b})"
  | .letE _ t v b _ => s!"(Z {frozenSer refs t} {frozenSer refs v} {frozenSer refs b})"
  | .lit (.natVal n) => s!"(N {n})"
  | .lit (.strVal s) => s!"(T {frozenLiteral refs s.quote})"
  | .mdata _ e => frozenSer refs e
  | .proj s i e => s!"(J {frozenName refs s} {i} {frozenSer refs e})"
  | e => s!"(? {frozenLiteral refs (toString e)})"

/-- Declared in this repository, not in the toolchain or a dependency. -/
private def frozenProject (env : Environment) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx => #[`VeriTile, `bench, `tests].contains env.header.moduleNames[idx.toNat]!.getRoot
  | none => Bool.true  -- the Triton DSL makes `true` a keyword

/-- The text that fixes a constant's meaning, and the constants that text mentions. -/
private def frozenEntry (refs : FrozenRefs) (info : ConstantInfo) : String × Array Name :=
  let (kind, value, more) : String × Option Expr × Array Name := match info with
    | .defnInfo d => ("def", some d.value, #[])
    | .inductInfo i => ("inductive", none, i.ctors.toArray)
    | .opaqueInfo _ => ("opaque", none, #[])
    | .ctorInfo _ => ("constructor", none, #[])
    | .axiomInfo _ => ("axiom", none, #[])
    | .thmInfo _ => ("theorem", none, #[])
    | _ => ("other", none, #[])
  (s!"{kind} : {frozenSer refs info.type}" ++ (match value with | some v => s!" := {frozenSer refs v}" | none => ""),
   info.type.getUsedConstants ++ (match value with | some v => v.getUsedConstants | none => #[]) ++ more)

/-- Binder annotations are recorded only for directly signed inductive
interfaces. The old expression serializer and theorem digests stay fixed. -/
private partial def frozenBinderInfos : Expr → List BinderInfo
  | .forallE _ t b bi | .lam _ t b bi => bi :: (frozenBinderInfos t ++ frozenBinderInfos b)
  | .app f a => frozenBinderInfos f ++ frozenBinderInfos a
  | .letE _ t v b _ => frozenBinderInfos t ++ frozenBinderInfos v ++ frozenBinderInfos b
  | .mdata _ e | .proj _ _ e => frozenBinderInfos e
  | _ => []

-- The Python reader expects one tab-separated record per line, not a pretty-print layout.
private def frozenList (xs : List String) : String :=
  "[" ++ String.intercalate "," (xs.map String.quote) ++ "]"

private def frozenNames (refs : FrozenRefs) (xs : List Name) : String := frozenList (xs.map (frozenName refs))

private def frozenBinderText (e : Expr) : String :=
  "[" ++ String.intercalate "," ((frozenBinderInfos e).map (fun bi => toString bi.toUInt64)) ++ "]"

private def frozenInductiveShape (refs : FrozenRefs) (env : Environment) (i : InductiveVal) : String :=
  let binders := i.ctors.map fun c =>
    s!"{frozenName refs c} {((env.find? c).map (fun info => frozenBinderText info.type)).getD "missing"}"
  s!"params {i.numParams} indices {i.numIndices} type binders {frozenBinderText i.type} constructors {frozenNames refs i.ctors} constructor binders {frozenList binders}"

/-- Traverse the registered parent DAG, including implicit parents of a
multiple-inheritance structure. Defaults can be overridden by a child, so
look up effective default functions on each structure's flattened fields. -/
private partial def frozenStructureShape (refs : FrozenRefs) (env : Environment) (root : Name) (work : List Name)
    (seen : NameSet) : List String × List Name :=
  match work with
  | [] => ([], [])
  | n :: rest =>
    if seen.contains n then frozenStructureShape refs env root rest seen else
    match getStructureInfo? env n with
    | none => frozenStructureShape refs env root rest (seen.insert n)
    | some s =>
      let fields := s.fieldNames.filterMap (getProjFnForField? env n)
      let projections := fields ++ s.parentInfo.map (·.projFn)
      let parents := s.parentInfo.map (·.structName)
      let defaults := (getStructureFieldsFlattened env n).filterMap (getEffectiveDefaultFnForField? env n)
      let inductiveShape := match env.find? n with
        | some (.inductInfo i) => frozenInductiveShape refs env i
        | _ => ""
      let marker := if n != root && isClass env n then " (class)" else ""
      let shape := s!"{frozenName refs n} {inductiveShape} fields {frozenNames refs s.fieldNames.toList} parents {frozenNames refs parents.toList} projections {frozenNames refs projections.toList} defaults {frozenNames refs defaults.toList}{marker}"
      let (shapes, roots) := frozenStructureShape refs env root (parents.toList ++ rest) (seen.insert n)
      (shape :: shapes, n :: (projections.toList ++ defaults.toList ++ roots))

/-- An explicitly signed type or definition is itself a dependency. Keep the
existing per-constant fingerprint unchanged, including for types already
under theorem rows. The signed type's own fingerprint records ordered
member names and interface metadata in addition to the dependency closure. -/
private def frozenSignedRoot (refs : FrozenRefs) (env : Environment) (info : ConstantInfo) : String × List Name :=
  let ty := frozenSer refs info.type
  match info with
  | .defnInfo _ => (ty, [info.name])
  | .inductInfo i =>
    -- Keep the existing outer marker for the directly signed type.
    let marker := if isClass env i.name then " (class)" else ""
    match getStructureInfo? env i.name with
    | none => (s!"{ty} (inductive {frozenInductiveShape refs env i}){marker}", [info.name])
    | some _ =>
      let (shape, roots) := frozenStructureShape refs env i.name [i.name] {}
      (s!"{ty} (structure {frozenList shape}){marker}", roots)
  | _ => (ty, [])

private partial def frozenClosure (env : Environment) (work : List Name) (seen : NameSet) : NameSet :=
  match work with
  | [] => seen
  | n :: rest =>
    if seen.contains n || !frozenProject env n then frozenClosure env rest seen else
    match env.find? n with
    | none => frozenClosure env rest seen
    | some info => frozenClosure env ((frozenEntry none info).2.toList ++ rest) (seen.insert n)

private def frozenAux (env : Environment) (info : ConstantInfo) : Option String := do
  let .str _ last := info.name | none
  let numbered (family : String) := (last.dropPrefix? family).any fun s =>
    !s.isEmpty && s.toString.toList.all Char.isDigit
  if Meta.isMatcherCore env info.name || (Meta.getSparseCasesOnInfoCore env info.name).isSome then
    return "matcher"
  if numbered "_proof_" || numbered "_aux_" then
    if let .thmInfo _ := info then return "theorem"
  none

elab "#frozenStatements " content:("content")? "[" names:str,* "]" : command => do
  let env ← getEnv
  let mut all : NameSet := {}
  let mut signed : Array (String × Name × ConstantInfo) := #[]
  for name in names.getElems do
    let some info := env.find? name.getString.toName | continue
    match info with
    | .opaqueInfo _ | .axiomInfo _ =>
      throwError "{info.name}: unsupported signed declaration (opaque, partial or axiom); use a transparent definition or a theorem"
    | .defnInfo d =>
      if d.safety == .partial then
        throwError "{info.name}: unsupported signed declaration (partial); use a transparent definition or a theorem"
    | _ => pure ()
    let owner := match env.getModuleIdxFor? info.name with
      | some idx => env.header.moduleNames[idx.toNat]!
      | none => env.mainModule
    signed := signed.push (name.getString, owner, info)
    let (_, roots) := frozenSignedRoot none env info
    let closure := frozenClosure env (roots ++ info.type.getUsedConstants.toList) {}
    for constant in closure.toList do
      liftIO <| IO.println s!"M\t{name.getString}\t{constant}"
      all := all.insert constant
  let mut refs : NameMap Nat := {}
  if content.isSome then
    for constant in all.toList do
      let some info := env.find? constant | continue
      let kind := frozenAux env info
      let privateName := (privateToUserName? constant).map toString
      if kind.isSome || privateName.isSome then
        let idx := refs.size
        refs := refs.insert constant idx
        let record := (Json.arr #[toJson kind, toJson privateName, toJson (info.levelParams.map toString)]).compress
        liftIO <| IO.println s!"K\t{constant}\t{idx}\t{record}"
  let format := if content.isSome then some refs else none
  for (name, owner, info) in signed do
    let (fp, _) := frozenSignedRoot format env info
    liftIO <| IO.println s!"S\t{name}\t{owner}\t{fp}"
  for constant in all.toList do
    let some info := env.find? constant | continue
    liftIO <| IO.println s!"D\t{constant}\t{(frozenEntry format info).1}"

/-- The .olean of every imported project module with Lake's hash of it, to compare with the output
its trace records. The hash restates `Lake.Hash.ofByteArray` of the v4.29.0 toolchain:
`mix nil (hash bytes)` with `Hash.nil = 1723`; recheck it when the toolchain changes. -/
elab "#frozenOutputHashes" : command => do
  for m in (← getEnv).header.moduleNames do
    if #[`VeriTile, `bench, `tests].contains m.getRoot then
      let path ← liftIO <| findOLean m
      let bytes ← liftIO <| IO.FS.readBinFile path
      liftIO <| IO.println s!"H\t{m}\t{path}\t{mixHash 1723 (hash bytes)}"
'''


def read(path, header, text=None):
    """Lines of a table (from `text` if given) and its data rows, keyed by line index."""
    if text is None:
        text = path.read_text() if path.exists() else '\t'.join(header)
    lines = text.splitlines()
    rows = {}
    for index, line in enumerate(lines):
        if not line.strip() or line.startswith('#'):
            continue
        fields = line.split('\t')
        if fields == header:
            continue
        if len(fields) != len(header) or not all(fields):
            raise ValueError(f'{path.name}:{index + 1}: expected {len(header)} nonempty tab-separated fields')
        if any(fields[0] == row[0] for row in rows.values()):
            raise ValueError(f'{path.name}:{index + 1}: duplicate {fields[0]}')
        rows[index] = fields
    return lines, rows


def header_imports(text):
    """The modules that the header of a Lean source imports.

    Comments are dropped (block comments nest); the header is an optional `module` and `prelude`, then
    `[public|private|meta]* import [all] Name` commands, and it ends at the first other token or at a
    doc comment (`/-!`, `/--`), after which Lean accepts no import."""
    def tokens():
        index = 0
        while index < len(text):
            if text.startswith(('/-!', '/--'), index):
                return
            if text.startswith('/-', index):
                depth, index = 1, index + 2
                while index < len(text) and depth:
                    pair = text[index:index + 2]
                    depth += {'/-': 1, '-/': -1}.get(pair, 0)
                    index += 2 if pair in ('/-', '-/') else 1
                continue
            token = HEADER_TOKEN.match(text, index)[0]
            index += len(token)
            if not token.startswith('--') and not token.isspace():
                yield token

    imports, name_next = [], False
    for token in tokens():
        if name_next and token == 'all':
            continue
        if name_next:
            imports.append(token)
            name_next = False
        elif token == 'import':
            name_next = True
        elif token not in ('module', 'prelude', 'public', 'private', 'meta'):
            break
    return imports


def hosted_skip(modules, listing, root=ROOT):
    """The listed modules with their reasons, and each of `modules` that is or imports one of them.

    `listing` has one module and its reason per line, tab-separated. Dependents are found through
    the import lines of the project's sources, so only the modules too large for the runner are listed."""
    listed = {}
    for number, line in enumerate(listing.read_text().splitlines(), 1):
        if not line.strip() or line.startswith('#'):
            continue
        module, _, reason = line.partition('\t')
        if not reason.strip() or not (root / (module.replace('.', '/') + '.lean')).exists():
            raise ValueError(f'{listing.name}:{number}: expected an existing module, a tab and a reason')
        listed[module] = reason.strip()

    @lru_cache(maxsize=None)
    def behind(module):
        if module in listed:
            return frozenset([module])
        path = root / (module.replace('.', '/') + '.lean')
        if not path.exists():  # Lean core, Mathlib and other packages
            return frozenset()
        return frozenset().union(*map(behind, header_imports(path.read_text())))

    return listed, {module: sorted(behind(module)) for module in sorted(modules) if behind(module)}


def _hosted_skip_listing():
    """Return the validated VERITILE_HOSTED_SKIP path when set, or None when unset."""
    listing = os.environ.get('VERITILE_HOSTED_SKIP')
    if not listing:
        return None
    if os.environ.get('GITHUB_ACTIONS') != 'true':
        raise ValueError('VERITILE_HOSTED_SKIP is for hosted runners only (GITHUB_ACTIONS=true); unset it')
    if listing != HOSTED_SKIP:
        raise ValueError(f'VERITILE_HOSTED_SKIP must be {HOSTED_SKIP}, the list check_frozen_base.py guards; '
                         f'got {listing!r}')
    return listing


def _tree_reader(root, git_ref=None):
    """Return `(exists, read_text)` for repo-relative paths on disk or in `git_ref`."""
    if git_ref is None:
        return (lambda rel: (root / rel).is_file()), (lambda rel: (root / rel).read_text())
    ls = subprocess.run(['git', 'ls-tree', '-r', '--name-only', git_ref], cwd=root, capture_output=True, text=True)
    if ls.returncode != 0:
        detail = (ls.stdout + ls.stderr).strip()
        raise ValueError(f'git ls-tree at {git_ref!r} failed: {detail}')
    files = {line.strip() for line in ls.stdout.splitlines() if line.strip()}
    cache = {}

    def read_text(rel):
        if rel not in cache:
            show = subprocess.run(['git', 'show', f'{git_ref}:{rel}'], cwd=root, capture_output=True, text=True)
            if show.returncode != 0:
                detail = (show.stdout + show.stderr).strip()
                raise ValueError(f'git show {git_ref}:{rel} failed: {detail}')
            cache[rel] = show.stdout
        return cache[rel]

    return (lambda rel: rel in files), read_text


def _hosted_skip_with_reader(modules, listed, exists, read_text):
    """Like `hosted_skip`, using `(exists, read_text)` so either HEAD or a git tree can be walked."""
    if not listed:
        return {}
    memo = {}

    def behind(module):
        if module in memo:
            return memo[module]
        memo[module] = set()
        found = {module} if module in listed else set()
        rel = module.replace('.', '/') + '.lean'
        if exists(rel):
            for imported in header_imports(read_text(rel)):
                if exists(imported.replace('.', '/') + '.lean'):
                    found |= behind(imported)
        memo[module] = found
        return found

    return {module: sorted(found) for module in sorted(modules) if (found := behind(module))}


def hosted_skip_closure(modules, listing, root=ROOT, git_ref=None):
    """Map every repo-relative Lean file in the hosted skip closure to its reasons.

    Includes:
    - every module listed in `listing`,
    - every signed module skipped because it is or imports a listed module, and
    - every project Lean module (existing `.lean` file under `root` or `git_ref`) transitively
      imported by any of the above.
    """
    exists, read_text = _tree_reader(root, git_ref)
    if git_ref is None:
        listed, skipped = hosted_skip(modules, listing, root)
        listing_name = listing.name
    else:
        rel_listing = str(listing.relative_to(root)).replace('\\', '/') if listing.is_absolute() else str(listing)
        if not exists(rel_listing):
            return {}
        listed = set()
        for lineno, raw in enumerate(read_text(rel_listing).splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                raise ValueError(f'{rel_listing}:{lineno}: expected `<module> <reason>`')
            if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.]*', parts[0]):
                raise ValueError(f'{rel_listing}:{lineno}: not a module name: {parts[0]}')
            listed.add(parts[0])
        skipped = _hosted_skip_with_reader(modules, listed, exists, read_text)
        listing_name = Path(rel_listing).name
    if not listed:
        return {}
    reasons = {}
    queue = []

    def add(module, reason):
        bucket = reasons.setdefault(module, set())
        if not bucket:
            queue.append(module)
        bucket.add(reason)

    for module in sorted(listed):
        add(module, f'listed in {listing_name}')
    for module, behind in sorted(skipped.items()):
        detail = '' if behind == [module] else f' (imports {", ".join(behind)})'
        add(module, f'skipped signed module{detail}')

    while queue:
        current = queue.pop(0)
        rel = current.replace('.', '/') + '.lean'
        if not exists(rel):
            continue
        for imported in header_imports(read_text(rel)):
            if exists(imported.replace('.', '/') + '.lean'):
                add(imported, f'imported by {current} (in the closure)')

    return {module.replace('.', '/') + '.lean': sorted(why) for module, why in sorted(reasons.items())}


def _compare_ref(base_ref, root=ROOT):
    merge_base = subprocess.run(['git', 'merge-base', base_ref, 'HEAD'], cwd=root, capture_output=True, text=True)
    return merge_base.stdout.strip() if merge_base.returncode == 0 and merge_base.stdout.strip() else base_ref


def check_hosted_skip_diff(modules, listing, changed_paths, root=ROOT, base_ref=None):
    """Fail when any changed path lies in the hosted skip closure (at HEAD or `base_ref`)."""
    closure = hosted_skip_closure(modules, listing, root)
    if base_ref is not None:
        base_closure = hosted_skip_closure(modules, listing, root, git_ref=_compare_ref(base_ref, root))
        for path, why in base_closure.items():
            merged = sorted(set(closure.get(path, [])) | set(why))
            closure[path] = merged
    if not closure:
        return {}
    normalized = sorted({str(p).strip().replace('\\', '/') for p in changed_paths if str(p).strip()})
    hits = {path: closure[path] for path in normalized if path in closure}
    if hits:
        details = '\n'.join(f'  {path}: {"; ".join(why)}' for path, why in hits.items())
        raise ValueError(
            'PR diff touches module(s) in the hosted skip closure: hosted runners do not build or fingerprint the skipped modules that are or depend on them:\n'
            f'{details}\n'
            'This PR requires the local gate (local-gate) before merge.'
        )
    return closure


def changed_files_since(base_ref, root=ROOT):
    """Return repo-relative files changed between `base_ref` and HEAD."""
    compare = _compare_ref(base_ref, root)
    diff = subprocess.run(['git', 'diff', '--no-renames', '--name-only', compare, 'HEAD'], cwd=root, capture_output=True, text=True)
    if diff.returncode != 0:
        detail = (diff.stdout + diff.stderr).strip()
        raise ValueError(f'git diff against {base_ref!r} failed: {detail}')
    return [line.strip() for line in diff.stdout.splitlines() if line.strip()]

def skipped_on_hosted(modules):
    """The signed modules this run leaves out under VERITILE_HOSTED_SKIP, printed; none without it."""
    listing = _hosted_skip_listing()
    if not listing:
        return {}
    listed, skipped = hosted_skip(modules, ROOT / listing, ROOT)
    # flushed at once: a step killed by its memory cap must still show the list
    print(f'[skip] hosted skip list {listing}: not built or checked here, checked locally each night', flush=True)
    for module, reason in listed.items():
        print(f'[skip]   listed {module}: {reason}', flush=True)
    for module, behind in skipped.items():
        print(f'[skip]   signed module {module}' + ('' if behind == [module] else f' (imports {", ".join(behind)})'),
              flush=True)
    return skipped


def content_fingerprints(statements, definitions, users, metadata, owners=None, private_aux=None):
    """Fold auxiliary constants into the exact name references emitted by one Lean program.

    `owners` and `private_aux` carry the private-name checks across the programs of one run."""
    by_name = {name: (kind, suffix, levels) for name, kind, suffix, levels in metadata.values()}
    marker = re.compile(r'\ue000([0-9]*);')
    canonical = {}
    owners = {} if owners is None else owners
    private_aux = {} if private_aux is None else private_aux

    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    def encode(value):
        return json.dumps(value, separators=(',', ':'), ensure_ascii=False)

    def render(text):
        # Keep distinct fields for raw bytes and resolved references. A literal
        # that spells a digest or marker cannot masquerade as a reference.
        parts, previous, end = [], '', 0
        for match in marker.finditer(text):
            previous += text[end:match.start()]
            end = match.end()
            if not match[1]:
                previous += '\ue000'
                continue
            parts.extend((previous, reference(metadata[int(match[1])][0])))
            previous = ''
        remaining = previous + text[end:]
        return encode(['references', *parts, remaining]) if parts else remaining

    @lru_cache(maxsize=None)
    def reference(name):
        kind, suffix, levels = by_name[name]
        if kind is None:
            return ['private', suffix]
        # The kernel checks theorem types. Their proof terms are immaterial.
        # Matcher types and bodies are both present in the definition record.
        text = encode([kind, levels, render(definitions[name])])
        key = (kind, digest(text))
        if key in canonical and canonical[key] != text:
            raise ValueError(f'auxiliary content hash collision at {name}')
        canonical[key] = text
        return key

    result, affected = {}, {}
    for name, text in definitions.items():
        kind, suffix, _ = by_name.get(name, (None, None, ()))
        if kind is not None:
            key = reference(name)
            if suffix is not None and private_aux.setdefault(suffix, key) != key:
                raise ValueError(f'conflicting private auxiliary content for {suffix}: {name}')
            continue
        key = '_private._.0.' + suffix if suffix is not None else name
        if owners.setdefault(key, name) != name:
            raise ValueError(f'conflicting private names for {key}: {owners[key]} and {name}')
        result[key] = digest(render(text))
        affected[key] = users.get(name, [])
    return ({n: (m, digest(render(t))) for n, (m, t) in statements.items()}, result, affected)


def elaborate(rows, jobs=1):
    """Hash each listed statement and every project constant under it, in up to `jobs` Lean processes."""
    modules = sorted({row[1] for row in rows})
    if subprocess.run(['lake', 'build', *modules], cwd=ROOT).returncode:
        raise ValueError('modules holding frozen statements do not build')
    before = snapshot(ROOT / '.lake/build/lib/lean')
    header = 'import Lean\n' + ''.join(f'import {m}\n' for m in modules) + LEAN
    # A statement's closure takes up to a minute to fingerprint, the imports seconds: in parallel,
    # each statement gets its own program (#969). The merged result does not depend on the split.
    shards = [rows] if jobs == 1 else [[row] for row in rows]
    programs = [header + '#frozenStatements content [' + ', '.join('"' + row[0] + '"' for row in shard) + ']\n'
                for shard in shards]
    programs[0] += '#frozenOutputHashes\n'
    with tempfile.TemporaryDirectory(prefix='veritile-frozen-') as temp:
        def run(index):
            path = Path(temp) / str(index) / 'Frozen.lean'
            path.parent.mkdir()
            path.write_text(programs[index])
            return subprocess.run(['lake', 'env', 'lean', str(path)], cwd=ROOT, text=True, capture_output=True)
        with ThreadPoolExecutor(jobs) as pool:
            outputs = list(pool.map(run, range(len(programs))))
    for shard, checked in zip(shards, outputs):
        if checked.returncode:
            # A killed program leaves no output tail: name its statement and return code.
            which = '' if jobs == 1 else f' for {shard[0][0]} (return code {checked.returncode})'
            raise ValueError(f'fingerprint program{which} did not elaborate:\n' +
                             checked.stdout[-2000:] + checked.stderr[-2000:])
    statements, definitions, users, hashes, source, owners, private_aux = {}, {}, {}, {}, {}, {}, {}
    for shard, checked in zip(shards, outputs):
        # `K` indices number the private and auxiliary constants of one program only (#669):
        # resolve them in that program, then merge the digests by name.
        texts, raw, uses, metadata = {}, {}, {}, {}
        for line in checked.stdout.splitlines():
            tag, name, text = line.split('\t', 2)
            if tag == 'S':
                owner, serialized = text.split('\t', 1)
                texts[name] = owner, serialized
            elif tag == 'D':
                raw[name] = text
            elif tag == 'K':
                index, record = text.split('\t', 1)
                metadata[int(index)] = (name, *json.loads(record))
            elif tag == 'H':
                olean, digest = text.split('\t')
                hashes[name] = Path(olean).resolve(), f'{int(digest):016x}.olean'
            else:
                uses.setdefault(text, []).append(name)
        found, digests, affected = content_fingerprints(texts, raw, uses, metadata, owners, private_aux)
        statements.update(found)
        for key, digest in digests.items():
            if definitions.setdefault(key, digest) != digest:
                raise ValueError(f'{key}: the fingerprint programs for {source[key]} and {shard[0][0]} give it '
                                 f'two different digests ({definitions[key]} and {digest}); a definition has '
                                 'one fingerprint, so the programs did not see the same constant')
            source.setdefault(key, shard[0][0])
            users.setdefault(key, []).extend(affected[key])
    # The fingerprints are only as good as the .olean files they were read from (#798).
    if not set(modules) <= set(hashes):
        raise ValueError('the fingerprint program did not hash ' + ', '.join(sorted(set(modules) - set(hashes))))
    for module, (olean, digest) in sorted(hashes.items()):
        trace = olean.with_suffix('.trace')
        if digest not in (json.loads(trace.read_text()).get('outputs', {}).get('o') or []):
            raise ValueError(f'{module}: its .olean is not the build output that Lake recorded for it; '
                             f'delete {trace} and run again')
        if identity(olean) != before.get(olean):
            raise ValueError(f'{module}: its .olean changed while the check read it; run it again')
    # Lake checks the imports of the statement modules too, so this covers every module hashed above.
    if subprocess.run(['lake', 'build', '--no-build', *modules], cwd=ROOT, capture_output=True).returncode:
        raise ValueError('modules holding frozen statements changed during the check; run it again')
    return statements, definitions, users


def snapshot(directory):
    """The identity of every .olean under `directory`, taken before the fingerprint program reads them.

    A concurrent `lake build` deletes a module's outputs before it rebuilds the module (#1003), so a
    listed file may be gone when it is read. Leave it out: a module the fingerprint program hashes
    and that is missing here fails the identity comparison in `elaborate`; no other module is read.
    """
    before = {}
    for olean in directory.rglob('*.olean'):
        try:
            before[olean.resolve()] = identity(olean)
        except FileNotFoundError:
            pass
    return before


def identity(olean):
    """The file behind an .olean path: replacing or rewriting it changes this."""
    status = olean.stat()
    return status.st_dev, status.st_ino, status.st_mtime_ns, status.st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tsv', type=Path, default=STATEMENTS)
    parser.add_argument('--definitions', type=Path, default=DEFINITIONS)
    parser.add_argument('--fill', action='store_true', help="record what is marked '-' or not recorded yet")
    parser.add_argument('--accept-definitions', action='store_true',
                        help='rewrite the definitions table to the current state')
    parser.add_argument('--check-pr-diff', metavar='BASE_REF',
                        help='fail if git diff against BASE_REF touches any file in the hosted skip closure')
    # Beyond about 32 the longest statement bounds the wall time; more jobs only cost memory (#969).
    parser.add_argument('--jobs', type=int, default=min(os.cpu_count() or 1, 32),
                        help='Lean processes to run at once (default: one per CPU, at most 32); '
                        '1 runs the single serial program')
    args = parser.parse_args()
    lines, rows = read(args.tsv, STATEMENT_HEADER)
    if args.check_pr_diff:
        if args.fill or args.accept_definitions:
            raise ValueError('--check-pr-diff cannot be combined with --fill or --accept-definitions')
        listing = _hosted_skip_listing()
        if not listing:
            print('[ok] VERITILE_HOSTED_SKIP is unset; hosted skip PR diff check skipped')
            return
        changed = changed_files_since(args.check_pr_diff, ROOT)
        closure = check_hosted_skip_diff({row[1] for row in rows.values()}, ROOT / listing, changed, ROOT, base_ref=args.check_pr_diff)
        if not closure:
            print(f'[ok] hosted skip list {listing} is empty; PR diff touches no skipped module')
        else:
            print(f'[ok] PR diff ({len(changed)} file(s)) touches none of {len(closure)} module(s) in the hosted skip closure')
        return
    definition_lines, definition_rows = read(args.definitions, DEFINITION_HEADER)
    recorded = {name: digest for name, digest in definition_rows.values()}
    if not rows:
        if recorded:
            raise ValueError(f'{args.definitions.name} has rows but no statement is signed')
        print('[ok] no frozen statement is recorded yet')
        return
    if args.jobs < 1:
        raise ValueError('--jobs must be at least 1')
    skipped = skipped_on_hosted({row[1] for row in rows.values()})
    if skipped and (args.fill or args.accept_definitions):
        raise ValueError('--fill and --accept-definitions need every signed module; unset VERITILE_HOSTED_SKIP')
    held = [row for row in rows.values() if row[1] in skipped]
    for name, module, _, _ in held:
        print(f'[skip] {name} ({module}): skipped on hosted, checked locally', flush=True)
    rows = {index: row for index, row in rows.items() if row[1] not in skipped}
    if not rows:
        raise ValueError('the hosted skip list leaves no signed statement to check')
    statements, definitions, users = elaborate(list(rows.values()), args.jobs)
    errors, unreached = [], []
    for index, (name, module, digest, signed) in rows.items():
        if name not in statements:
            errors.append(f'{name}: not declared in {module}')
            continue
        owner, fingerprint = statements[name]
        if owner != module:
            errors.append(f'{args.tsv.name}:{index + 1}: {name}: recorded module {module}, declared in {owner}')
        elif digest == '-' and args.fill:
            lines[index] = '\t'.join([name, module, fingerprint, signed])
        elif digest == '-':
            errors.append(f'{name}: no fingerprint recorded; run with --fill at sign-off')
        elif digest != fingerprint:
            errors.append(f'{name}: statement changed since sign-off (recorded {digest}, now {fingerprint})')
    if args.accept_definitions:
        recorded = dict(definitions)
    elif args.fill:
        recorded.update({name: digest for name, digest in definitions.items() if name not in recorded})
    for name in sorted(set(recorded) | set(definitions)):
        affected = ', '.join(sorted(users.get(name, [])))
        if name not in definitions and skipped:
            unreached.append(name)  # it may be under a skipped statement only
        elif name not in definitions:
            errors.append(f'{name}: recorded, but no signed statement depends on it any more')
        elif name not in recorded:
            errors.append(f'{name}: not recorded, and now under {affected}')
        elif recorded[name] != definitions[name]:
            errors.append(f'{name}: definition changed since it was recorded; affects {affected}')
    if errors:
        raise ValueError('frozen statements differ from their sign-off:\n' + '\n'.join(errors) +
                         '\nA changed definition changes what the signed statements say. After review, '
                         'record the new state with --accept-definitions.')
    if args.fill:
        args.tsv.write_text('\n'.join(lines) + '\n')
    if args.fill or args.accept_definitions:
        comments = [line for line in definition_lines if line.startswith('#')]
        table = ['\t'.join(DEFINITION_HEADER)] + [f'{name}\t{recorded[name]}' for name in sorted(recorded)]
        args.definitions.write_text('\n'.join(comments + table) + '\n')
    print(f'[ok] {len(rows)} frozen statement(s) and {len(definitions)} definition(s) under them '
          'match their recorded fingerprints')
    if skipped:
        for name in unreached:
            print(f'[skip] definition {name}: no checked statement reaches it; checked locally')
        message = (f'{len(held)} frozen statement(s) in {len(skipped)} module(s) and {len(unreached)} recorded '
                   'definition(s) that no checked statement reaches: skipped on hosted, checked locally, not passed')
        print(f'[skip] {message}')
        if os.environ.get('GITHUB_ACTIONS') == 'true':
            print(f'::warning title=Skipped on the hosted runner::{message}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        print(f'[FAIL] {error}', file=sys.stderr)
        raise SystemExit(1)
