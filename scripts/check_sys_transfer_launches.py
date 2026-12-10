"""List the launches that can meet model limitation ML1 (LIT-c10, #1462), and fail on a new one.

ML1 ([documents/dist/ModelLimitations.md](../documents/dist/ModelLimitations.md)): the signed
`Mode.Pairs` puts no `reach` condition on a pair of CUDA atomics, so under `reach = .ownRank` a
cross-rank `.atomic .sys` edge can carry a cell that NVSHMEM delivered at one rank to a third rank.
Two kinds of site are listed:

- `launch`: a `Launch` literal (a `reach :=` field) whose reach is not `.global` (`.ownRank`, or a
  variable, which includes `.ownRank`), where the file or a `bench/`/`tests/`/`VeriTile/Staging/`
  module it imports, directly or transitively, has both an `.atomic .sys` access (`.sys`, `"sys"`,
  `Scope.sys`, an intra-node `dl.notify`) and a transfer (`.initiate`, `Transfer`, `putmem…`,
  `getmem…`).
- `sys-completion`: a hand-written `Transfer` whose completion bump has mode `.atomic .sys …`,
  either inline or through a `Bump` definition of the same file. The completion is then itself a
  CUDA atomic release, which pairs with an `.atomic .sys` acquire on any rank whatever the reach.

Every listed site needs an entry in scripts/sys-transfer-launches.tsv with a reason. The gate fails
on a site that is not listed; a listed site that is no longer found is only reported.

shortcut: this is a text scan over comment-stripped sources (strings kept, so `triton { … "sys" … }`
counts). It does not see a launch built without a `reach :=` field (anonymous constructor, or
`{ l with … }` that adds `.sys` accesses to a launch defined elsewhere), a theorem over an arbitrary
`l : Launch` whose reach it leaves free, a completion mode passed as a variable, or evidence that
only a `VeriTile/` core module supplies. Evidence is per file and import closure, not per launch, so
a listed site may not itself contain both. Reading the elaborated launches in Lean would close this.
"""
import functools
from pathlib import Path
import re
import subprocess
import sys

from bench.audit_source import _lean_namespace_at, strip_lean_comments

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "scripts/sys-transfer-launches.tsv"
SCOPE = ("bench/", "tests/", "VeriTile/")
CLOSURE = ("bench/", "tests/", "VeriTile/Staging/")
DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable|nonrec|partial)\s+)*"
                  r"(theorem|lemma|def|abbrev|instance|example)\b\s*([\w.'?!]*)", re.M)
IMPORT = re.compile(r"^(?:(?:public|meta|private)\s+)*import\s+(.*)$", re.M)
# a structure field, not a named argument `(reach := …)`
REACH = re.compile(r"(?:^|[{,])\s*reach\s*:=\s*([^\s,}]+)", re.M)
SYS = re.compile(r"\.sys\b|\bScope\.sys\b|\"sys\"|\.intraNode\b")
TRANSFER = re.compile(r"\.initiate\b|\bTransfer\b|\bTransferPlan\b|\bputmem\w*|\bgetmem\w*")
SYS_BUMP = r"⟨[^⟨⟩]*\.atomic\s+\.sys\b[^⟨⟩]*⟩"
BUMP_DEF = re.compile(rf"^(?:(?:private|protected|noncomputable)\s+)*(?:def|abbrev)\s+([\w']+)\s*(?::\s*Bump\s*)?:=\s*{SYS_BUMP}",
                      re.M)
COMPLETION = re.compile(r"\bcompletion\s*:=\s*some\s*")
# ⟨src, dst, nbi, some c⟩ with list literals of at most a few hundred characters
ANON = re.compile(r"⟨\s*\[[^\]]{0,300}\]\s*,\s*\[[^\]]{0,300}\]\s*,\s*[\w.]+\s*,\s*some\s*")


def source_files(root):
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.lean"], cwd=root,
    ).decode().split("\0")
    return [name for name in files if name and name.startswith(SCOPE) and (root / name).is_file()]


def closure(name, modules, code):
    """`name` and the `bench/`, `tests/` and `VeriTile/Staging/` modules it imports, transitively."""
    reached, pending = {name}, [name]
    while pending:
        for line in IMPORT.findall(code(pending.pop())):
            for module in line.replace("«", "").replace("»", "").split():
                found = modules.get(module)
                if found and found.startswith(CLOSURE) and found not in reached:
                    reached.add(found)
                    pending.append(found)
    return reached


def completion_is_sys(text, bumps):
    """The completion term at the start of `text` is a `.atomic .sys` bump."""
    if re.match(SYS_BUMP, text):
        return True
    name = re.match(r"\(?([\w']+)\)?", text)
    return bool(name) and name[1] in bumps


def scan(root=ROOT):
    """Sorted list of (kind, file, declaration, line, detail)."""
    names = source_files(root)
    modules = {name[:-len(".lean")].replace("/", "."): name for name in names}
    raw = functools.cache(lambda name: (root / name).read_text())
    code = functools.cache(lambda name: strip_lean_comments(raw(name)))
    has = functools.cache(lambda name, pattern: bool(pattern.search(code(name))))
    reach_of = functools.cache(lambda name: closure(name, modules, code))
    hits = []

    def where(name, text, offset):
        decls = [d for d in DECL.finditer(text) if d.start() <= offset]
        decl = (decls[-1][2] or decls[-1][1]) if decls else "?"
        return ".".join((*_lean_namespace_at(text, offset), decl)), text.count("\n", 0, offset) + 1

    for name in names:
        if "reach" not in raw(name) and ".sys" not in raw(name):
            continue
        text = code(name)
        for match in REACH.finditer(text):
            if match[1] == ".global":
                continue
            reached = reach_of(name)
            if any(has(n, SYS) for n in reached) and any(has(n, TRANSFER) for n in reached):
                hits.append(("launch", name, *where(name, text, match.start(1)), f"reach := {match[1]}"))
        bumps = set(BUMP_DEF.findall(text))
        starts = [m.end() for m in COMPLETION.finditer(text)] + [m.end() for m in ANON.finditer(text)]
        for start in sorted(set(starts)):
            if completion_is_sys(text[start:start + 200], bumps):
                hits.append(("sys-completion", name, *where(name, text, start), "completion .atomic .sys"))
    return sorted(set(hits))


def allowlist(path=ALLOWLIST):
    """{(kind, file, declaration): reason} from a tab-separated file; `#` starts a comment line."""
    entries = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            kind, name, decl, reason = line.split("\t")
            entries[kind, name, decl] = reason
    return entries


def check(root=ROOT, listed=None):
    """(problems, notes): unlisted sites fail; listed sites no longer found are notes."""
    listed = allowlist(root / "scripts/sys-transfer-launches.tsv") if listed is None else listed
    hits = scan(root)
    found = {(k, f, d) for k, f, d, _, _ in hits}
    problems = [f"{f}:{line}: unlisted {k} site in {d} ({detail})"
                for k, f, d, line, detail in hits if (k, f, d) not in listed]
    notes = [f"{f}: listed {k} site in {d} not found" for k, f, d in sorted(set(listed) - found)]
    return problems, notes, hits


def main():
    problems, notes, hits = check()
    for kind, name, decl, line, detail in hits:
        print(f"{kind}\t{name}:{line}\t{decl}\t{detail}")
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        print("A launch with reach other than `.global`, an `.atomic .sys` access and a transfer, or a transfer "
              "completed by an `.atomic .sys` bump, may use model limitation ML1 "
              "(documents/dist/ModelLimitations.md). Check whether a theorem carries an NVSHMEM-delivered cell "
              "to a rank other than its destination through a cross-rank `.atomic .sys` edge, then list the "
              "site in scripts/sys-transfer-launches.tsv with the answer as its reason.", file=sys.stderr)
        return 1
    print(f"{len(hits)} sys-scope transfer sites, all listed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
