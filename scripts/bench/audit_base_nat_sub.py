#!/usr/bin/env python3
"""List compiled natural Op.sub applications and theorem references as JSON.

Run from a checkout with the project's dependencies. With no module arguments
the scope is the registered base/single-GPU benchmark, library and test modules.
Pass --no-build only to inspect artifacts already built at the same revision.
"""
import argparse
import collections
import json
import re
from pathlib import Path
import subprocess
import sys
import tempfile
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


def run(names, build, unavailable):
    if build:
        build_cmd = ["lake", "build", *(n + ":olean" for n in names)]
        failed = set()
        with subprocess.Popen(build_cmd, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                sys.stderr.write(line)
                if line.startswith("- "):
                    target = line[2:].strip()
                    if target in names:
                        failed.add(target)
        if process.returncode:
            if failed:
                unavailable.extend(n for n in names if n in failed)
                remaining = [n for n in names if n not in failed]
                if remaining:
                    yield from run(remaining, True, unavailable)
            elif len(names) == 1:
                unavailable.append(names[0])
            else:
                mid = len(names) // 2
                yield from run(names[:mid], True, unavailable)
                yield from run(names[mid:], True, unavailable)
            return
    result = subprocess.run(["lake", "env", "lean", "--run", str(DRIVER), *names],
                            cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
    for line in result.stdout.splitlines():
        yield json.loads(line)


def anonymous_quotations(names):
    """Locate anonymous source clients, which Lean does not save as declarations."""
    if __package__:
        from .lean_import_scan import lean_code_mask
    else:
        from lean_import_scan import lean_code_mask
    start = re.compile(r"(?m)^[ \t]*(?P<command>example|#check|#eval|#guard|#reduce)\b")
    stop = re.compile(r"(?m)^[ \t]*(?:end\b|example\b|(?:private\s+|noncomputable\s+)?"
                      r"(?:def|theorem|lemma|abbrev)\b|#\w+|namespace\b)")
    rows = []
    for name in names:
        text = (ROOT / Path(*name.split(".")).with_suffix(".lean")).read_text()
        if "triton" not in text:
            continue
        code = lean_code_mask(text)
        for match in start.finditer(code):
            end = stop.search(code, match.end())
            fragment = code[match.end():end.start() if end else len(code)]
            if not re.search(r"\btriton\s*\{", fragment):
                continue
            line = text.count("\n", 0, match.start()) + 1
            prefix = text[:match.start()].splitlines()
            if any("#guard_msgs" in x for x in prefix[-2:]) and any(
                    "error:" in x for x in prefix[-7:]):
                status = "expected diagnostic"
            elif "fail_if_success" in fragment:
                status = "expects elaboration to fail"
            else:
                status = "inspect source"
            rows.append([name, line, match["command"], status])
    return rows


def inspect_failed(name):
    """Inspect the environment *after* the original source, keeping its failures."""
    relative = Path(*name.split(".")).with_suffix(".lean")
    trailer = (Path(__file__).with_name("base_nat_sub_after_errors.lean.inc")).read_bytes()
    with tempfile.TemporaryDirectory() as directory:
        probe = Path(directory) / relative
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_bytes((ROOT / relative).read_bytes() + trailer)
        result = subprocess.run(
            ["lake", "env", "lean", "--root=" + directory, str(probe)],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
    marker = "BASE-NAT-SUB-PARTIAL "
    rows = [line[len(marker):] for line in result.stdout.splitlines() if line.startswith(marker)]
    if result.returncode == 0 or len(rows) != 1:
        return {"probe_exit": result.returncode, "completed_environment": False}
    return json.loads(rows[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    names = args.modules or modules()
    direct = collections.defaultdict(list)
    owners, reverse = {}, collections.defaultdict(set)
    unavailable = []
    for i in range(0, len(names), 16):
        for kind, mod, decl, theorem, *tail in run(names[i:i+16], not args.no_build, unavailable):
            owners[decl] = (mod, theorem)
            if kind == "deps":
                for dep in set(tail[0]):
                    reverse[dep].add(decl)
            else:
                direct[mod, decl].append(tail)
    # A reachability path means declaration dependence, not that a theorem
    # asserts Python equality or that all of its hypotheses can be satisfied.
    reached = {d for _, d in direct}
    queue = collections.deque(sorted(reached))
    while queue:
        for dep in reverse[queue.popleft()]:
            if dep not in reached:
                reached.add(dep)
                queue.append(dep)
    report = {
        "modules": names,
        "failed_build": unavailable,
        "anonymous_source_clients": anonymous_quotations(names),
        "partial_elaboration": {n: inspect_failed(n) for n in unavailable},
        "declarations": len(owners),
        "direct": [{"module": mod, "declaration": d, "theorem": owners[d][1],
                    "operands": operands} for (mod, d), operands in sorted(direct.items())],
        "dependent_theorems": sorted(d for d in reached if d in owners and owners[d][1]),
    }
    json.dump(report, sys.stdout, indent=2)
    print()
    if unavailable:
        raise SystemExit(f"unbuilt modules: {unavailable}")


if __name__ == "__main__":
    main()
