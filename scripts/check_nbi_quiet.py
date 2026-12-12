"""Report every NBI call with no `quiet` on some path to kernel exit, and gate the D2 sources (#1526).

Owner decision of 2026-12-10 (#1448 question 2 (b)), a precondition of the D2 ledger signature: an
unsigned frontend lint "reports every NBI site with no `quiet` on some path to kernel exit". The signed
model completes NBI transfers without `quiet` (`Shmem.lowerCopy`), so no theorem can tell whether a kernel
calls it; this script is the source-level report.

A site is a call whose name contains `_nbi` (`libshmem_device.getmem_nbi_block`, `putmem_signal_nbi_warp`,
...). It is reported when some path from the call to the end of its function (a `return` or the last
statement) passes no `libshmem_device.quiet()` call. Only that call counts as completion (coordinator
decision of 2026-12-12, literal reading): `barrier_all*`, a host-side stream barrier, `fence()`, a signal
wait or a `quiet` on another receiver do not. A `quiet()` that may not run (inside a conditional expression,
a non-first operand of `and`/`or`, a lambda or a comprehension) does not count either.

- Report: every site in a `bench/**/*.py` file is printed on every run; these never fail the run.
- Gate: in the D2 sources (`GATED`), every site needs an entry in scripts/nbi-quiet-d2.tsv with a reason.
  An unlisted D2 site fails, and so does a listed entry that is no longer found.

shortcut: this is a path analysis over the Python AST of each function, not the lowered program. It does
not correlate branch conditions (a put and a `quiet()` under two separate `if pid == 0` give a path with
the put and no `quiet()`, so T08's `reduce_scatter_ring_push_1d_intra_node_rma_kernel` is reported), does
not follow calls into other functions (a `quiet()` inside a helper does not count, a helper's own sites are
reported at the helper's exit), and treats every loop as possibly running zero times. Aliased NBI calls
(`g = libshmem_device.getmem_nbi_block; g(...)`, or an import `as` a name without `_nbi`) are not detected.
A function with an NBI site and a compound statement the analysis does not model (`try`, `match`,
`async for`, `async with`) fails closed. Reading the lowered Lean roots would close this.

An entry is keyed by (file, function, call), not by line or content: two sites of the same call in one
function share one entry. Recheck the reason whenever the listed function changes.
"""
import ast
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = "scripts/nbi-quiet-d2.tsv"
# statements whose paths the analysis does not model: a function with an NBI site and one of these fails closed
UNMODELLED = tuple(getattr(ast, n) for n in ("Try", "TryStar", "Match", "AsyncFor", "AsyncWith") if hasattr(ast, n))
class Unmodelled(ValueError):
    """A statement the path analysis does not model, in a function with an NBI site."""


GATED = ("bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py",
         "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py")


def call_name(call):
    return call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")


def is_quiet(call):
    f = call.func
    return isinstance(f, ast.Attribute) and f.attr == "quiet" and isinstance(f.value, ast.Name) and f.value.id == "libshmem_device"


def calls_in(node, certain=True):
    """(call, certain) for each call in `node`; `certain` is false where the call may not run."""
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        certain = False
    for field, child in ast.iter_fields(node):
        children = child if isinstance(child, list) else [child]
        for index, item in enumerate(children):
            if not isinstance(item, ast.AST):
                continue
            sure = certain and not (isinstance(node, ast.IfExp) and field != "test") \
                and not (isinstance(node, ast.BoolOp) and index > 0)
            yield from calls_in(item, sure)
    if isinstance(node, ast.Call):
        yield node, certain


class Paths:
    """Sets of NBI sites still pending: `exits` at the function's end, `breaks`/`continues` of the innermost loop."""

    def __init__(self):
        self.exits, self.breaks, self.continues = set(), set(), set()

    def block(self, body, pending):
        for statement in body:
            pending = self.statement(statement, pending)
        return pending

    def statement(self, s, pending):
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return pending  # analysed on its own
        if isinstance(s, UNMODELLED):
            raise Unmodelled(f"line {s.lineno}: `{type(s).__name__}` statement in a function with an NBI site is not modelled")
        if isinstance(s, ast.If):
            pending = self.calls(s.test, pending)
            return self.block(s.body, pending) | self.block(s.orelse, pending)
        if isinstance(s, (ast.For, ast.While)):
            head = self.calls(s.iter if isinstance(s, ast.For) else s.test, pending)
            outer = self.breaks, self.continues
            while True:
                self.breaks, self.continues = set(), set()
                after = head | self.block(s.body, head) | self.continues
                if after == head:
                    break
                head = after
            breaks = self.breaks
            self.breaks, self.continues = outer
            return self.block(s.orelse, head) | breaks
        if isinstance(s, ast.With):
            for item in s.items:
                pending = self.calls(item.context_expr, pending)
            return self.block(s.body, pending)
        if isinstance(s, ast.Return):
            self.exits |= self.calls(s, pending)
            return set()
        if isinstance(s, ast.Break):
            self.breaks |= pending
            return set()
        if isinstance(s, ast.Continue):
            self.continues |= pending
            return set()
        return self.calls(s, pending)

    @staticmethod
    def calls(node, pending):
        if node is None:
            return pending
        pending = set(pending)
        for call, certain in sorted(calls_in(node), key=lambda c: (c[0].lineno, c[0].col_offset)):
            name = call_name(call)
            if "_nbi" in name:
                pending.add((call.lineno, name))
            elif certain and is_quiet(call):
                pending = set()
        return pending


def sites(text):
    """Sorted (line, function, call) of the NBI sites with no `quiet()` on some path to their function's end."""
    found = set()
    for function in ast.walk(ast.parse(text)):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                isinstance(c, ast.Call) and "_nbi" in call_name(c) for c in ast.walk(function)):
            paths = Paths()
            paths.exits |= paths.block(function.body, set())
            found |= {(line, function.name, name) for line, name in paths.exits}
    return sorted(found)


def scan(root=ROOT):
    """Sorted (file, line, function, call) over the tracked and untracked `bench/` Python files."""
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "bench/*.py"], cwd=root,
    ).decode().split("\0")
    hits = []
    for name in sorted(n for n in names if n and (root / n).is_file()):
        text = (root / name).read_text()
        if "_nbi" in text:
            try:
                hits += [(name, *site) for site in sites(text)]
            except Unmodelled as error:
                raise Unmodelled(f"{name}: {error}") from None
    return hits


def allowlist(path):
    """{(file, function, call): reason} from a tab-separated file; `#` starts a comment line."""
    entries = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, function, call, reason = line.split("\t")
            entries[name, function, call] = reason
    return entries


def check(root=ROOT, listed=None):
    """(problems, hits): unlisted D2 sites and listed entries no longer found are problems."""
    listed = allowlist(root / ALLOWLIST) if listed is None else listed
    hits = scan(root)
    gated = {(f, fn, c) for f, _, fn, c in hits if f in GATED}
    problems = [f"{f}:{line}: unlisted NBI site with no quiet on some path to exit in {fn} ({c})"
                for f, line, fn, c in hits if (f, fn, c) in gated - set(listed)]
    problems += [f"{f}: listed NBI site in {fn} ({c}) not found" for f, fn, c in sorted(set(listed) - gated)]
    return problems, hits


def main():
    try:
        problems, hits = check()
    except Unmodelled as error:
        print(f"{error}; the NBI analysis fails closed on it (#1526): rewrite it or extend the analysis", file=sys.stderr)
        return 1
    for name, line, function, call in hits:
        print(f"{'gated' if name in GATED else 'report'}\t{name}:{line}\t{function}\t{call}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        print(f"Each D2 NBI site with no quiet() on some path to its function's exit needs an entry in {ALLOWLIST} "
              "with a reason (#1526); remove entries whose site is gone.", file=sys.stderr)
        return 1
    gated = sum(name in GATED for name, *_ in hits)
    print(f"{len(hits)} NBI sites with no quiet on some path to exit; {gated} in D2, all listed; "
          f"{len(hits) - gated} reported only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
