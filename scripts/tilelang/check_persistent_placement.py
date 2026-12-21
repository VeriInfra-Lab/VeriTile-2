"""Check the launch side of Persistent.lean on its two executable quotations.

The source model is tile-ai/tilelang@35850c0, src/ir.cc:157-237. This
syntactic check does not prove positive symbolic bounds, tile independence
or arithmetic safety. Admission-only examples are outside this roster.
"""
import ast
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.transcribe_tilelang_roots import as_python

CLIENT = "tests/lean/TileLangPersistent.lean"
FIXTURES = {"persistentFixture", "symbolicPersistentFixture"}
SCAN = ("bench/tilelang", "scripts/fixtures/tilelang_roots")


def call(node, name):
    return isinstance(node, ast.Call) and ast.unparse(node.func) == name


def check_program(source, label):
    """Accept the direct one-dimensional launch form used by both witnesses."""
    tree = ast.parse(source, filename=label)
    launches = [n for n in ast.walk(tree) if isinstance(n, ast.With)]
    loops = [n for n in ast.walk(tree) if call(n, "T.Persistent")]
    if len(launches) != 1 or len(loops) != 1 or len(launches[0].items) != 1:
        raise ValueError(f"{label}: expected one launch and one persistent loop")
    launch = launches[0]
    item, = launch.items
    kernel = item.context_expr
    if (not call(kernel, "T.Kernel") or len(kernel.args) != 1
            or not isinstance(item.optional_vars, ast.Name)
            or any(k.arg != "threads" for k in kernel.keywords)):
        raise ValueError(f"{label}: expected a one-dimensional kernel with one block index")
    if len(launch.body) != 1 or not isinstance(launch.body[0], ast.For) or launch.body[0].iter is not loops[0]:
        raise ValueError(f"{label}: expected a direct persistent loop, without intervening code")
    loop = launch.body[0]
    bx = item.optional_vars.id
    if len(loop.iter.args) != 3 or any(k.arg != "group_size" for k in loop.iter.keywords):
        raise ValueError(f"{label}: unexpected persistent arguments")
    _, wave, index = loop.iter.args
    if not isinstance(index, ast.Name) or index.id != bx:
        raise ValueError(f"{label}: index must be the enclosing block index")
    if (not isinstance(wave, (ast.Name, ast.Constant))
            or isinstance(wave, ast.Constant) and (type(wave.value) is not int or wave.value <= 0)
            or ast.dump(kernel.args[0]) != ast.dump(wave)):
        raise ValueError(f"{label}: launch size must match wave_size")
    if any(isinstance(n, ast.Name) and n.id == bx and n is not index for n in ast.walk(loop)):
        raise ValueError(f"{label}: block index used or rebound outside the index argument")


def check(text, tracked):
    for path, source in tracked.items():
        # Include plain aliases such as P = T.Persistent outside the fixture roster.
        if re.search(r"\bPersistent(?:\s*\(|\s+as\b)|\b\w+\s*=\s*(?:\w+\.)*Persistent\b", source):
            raise ValueError(f"{path}: unregistered Persistent source, extend the placement roster")
    names = set()
    pattern = r"^(?:private\s+)?def\s+(\w+)\s*:\s*Program\s*:=\s*(tilelang \{.*?^\})"
    for match in re.finditer(pattern, text, re.M | re.S):
        name, quotation = match.groups()
        if name in names:
            raise ValueError(f"{name}: duplicate quotation")
        names.add(name)
        check_program(as_python(quotation.replace("}; return main", "}\nreturn main")), name)
    if names != FIXTURES:
        raise ValueError(f"{CLIENT}: unexpected fixture roster {sorted(names)}")
    return len(names)


def main():
    paths = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z", "--", *SCAN],
                                    text=True).split("\0")
    tracked = {p: (ROOT / p).read_text() for p in paths if p.endswith((".py", ".py.txt", ".lean"))}
    try:
        count = check((ROOT / CLIENT).read_text(), tracked)
    except (ValueError, SyntaxError) as exc:
        print(f"Persistent placement: FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"Persistent placement: OK ({count} quotations, no registered production uses)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
