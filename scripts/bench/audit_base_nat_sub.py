#!/usr/bin/env python3
"""List compiled natural Op.sub applications and theorem references as JSON.

Run from a checkout with the project's dependencies. With no module arguments
the scope is the registered base/single-GPU benchmark, library and test modules.
Pass --no-build only to inspect artifacts already built at the same revision.
"""
import argparse
import collections
import json
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "scripts/BaseNatSubAudit.lean"
DISTRIBUTED = ("VeriTile.Dist.", "VeriTile.Staging.Dist.", "bench.dist.", "tests.lean.dist.")
TILELANG = ("VeriTile.TileLang.", "tests.lean.tilelang.")


def modules():
    config = tomllib.loads((ROOT / "lakefile.toml").read_text())
    patterns = [p for lib in config["lean_lib"] for p in lib.get("globs", [])]
    paths = subprocess.check_output(
        ["git", "ls-files", "VeriTile/*.lean", "bench/*.lean", "tests/*.lean"],
        cwd=ROOT, text=True,
    ).splitlines()
    result = []
    for path in map(Path, paths):
        name = ".".join(path.with_suffix("").parts)
        if name.startswith(DISTRIBUTED + TILELANG):
            continue
        if any(name.startswith(p[:-1]) if p.endswith(("+", "*")) else name == p
               for p in patterns):
            result.append(name)
    return result


def run(names, build):
    if build:
        subprocess.run(["lake", "build", *(n + ":olean" for n in names)],
                       cwd=ROOT, stdout=sys.stderr, check=True)
    result = subprocess.run(["lake", "env", "lean", "--run", str(DRIVER), *names],
                            cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
    for line in result.stdout.splitlines():
        yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    names = args.modules or modules()
    direct = collections.defaultdict(list)
    owners, reverse = {}, collections.defaultdict(set)
    for i in range(0, len(names), 16):
        for kind, mod, decl, theorem, *tail in run(names[i:i+16], not args.no_build):
            owners[decl] = (mod, theorem)
            if kind == "deps":
                for dep in set(tail[0]):
                    reverse[dep].add(decl)
            else:
                direct[decl].append(tail)
    # A reachability path means declaration dependence, not that a theorem
    # asserts Python equality or that all of its hypotheses can be satisfied.
    reached = set(direct)
    queue = collections.deque(sorted(reached))
    while queue:
        for dep in reverse[queue.popleft()]:
            if dep not in reached:
                reached.add(dep)
                queue.append(dep)
    report = {
        "modules": names,
        "declarations": len(owners),
        "direct": [{"module": owners[d][0], "declaration": d,
                    "theorem": owners[d][1], "operands": direct[d]} for d in sorted(direct)],
        "dependent_theorems": sorted(d for d in reached if d in owners and owners[d][1]),
    }
    json.dump(report, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
