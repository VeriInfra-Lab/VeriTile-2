#!/usr/bin/env python3
"""Compare TileScaleSubset's DeepEP call-site table with the pinned Python AST."""
import argparse
import ast
from collections import Counter
from pathlib import Path
import re
import subprocess

PIN = "9ba8a605d347f600a95d0275e2639cb00122c084"
DIRECTORY = "examples/distributed/deepseek_deepep/intranode"
DOCUMENT = Path(__file__).resolve().parents[2] / "documents/dist/TileScaleSubset.md"
FILES = {"D": "dispatch", "C": "combine", "L": "get_dispatch_layout"}
# Every other T.* call is a candidate. In particular, a new operation in the
# pinned sources cannot disappear because the table lacks its spelling.
LOCAL = set("Kernel Tensor alloc_local alloc_shared alloc_var cast ceildiv clear dynamic "
            "get_thread_binding if_then_else min serial truncdiv vectorized".split())
MODES = {
    ("ld", "gpu", "weak", True): "plain access for these weak or non-caching loads",
    ("ld", "gpu", "volatile", False): "relaxed GPU-scope atomic load",
    ("ld", "sys", "acquire", False): "system-scope acquire load",
    ("ld", "cta", "acquire", False): "CTA-scope acquire",
    ("st", "gpu", "weak", False): "default weak mode",
    ("st", "sys", "relaxed", False): "system-scope relaxed store",
    ("st", "sys", "release", False): "system-scope release store",
    ("st", "cta", "release", False): "CTA-scope release",
}


def t_call(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if isinstance(node.func.value, ast.Name) and node.func.value.id == "T":
            return node.func.attr
    return None


def source_sites(checkout):
    sites = Counter()
    for tag, filename in FILES.items():
        obj = f"{PIN}:{DIRECTORY}/{filename}.py"
        blob = subprocess.check_output(["git", "-C", str(checkout), "show", obj])
        tree = ast.parse(blob, filename=filename)
        parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        for call in ast.walk(tree):
            name = t_call(call)
            if name is None or name in LOCAL:
                continue
            detail = ""
            if name in {"ld", "st"}:
                modes = {k.arg: ast.literal_eval(k.value) for k in call.keywords
                         if k.arg in {"scope", "sem", "nc"}}
                mode = (name, modes.get("scope", "gpu"), modes.get("sem", "weak"),
                        modes.get("nc", False))
                if mode not in MODES:
                    raise ValueError(f"{tag}:{call.lineno}: unknown access profile {mode}")
                detail = MODES[mode]
            elif name == "sync_threads":
                if call.keywords or len(call.args) not in (0, 2):
                    raise ValueError(f"{tag}:{call.lineno}: unexpected sync_threads operands")
                if call.args:
                    name = "sync_threads(id,count)"
            elif name == "put_warp":
                if [t_call(arg) for arg in call.args[:2]] != ["address_of", "address_of"]:
                    raise ValueError(f"{tag}:{call.lineno}: missing put_warp address operands")
            elif name == "address_of":
                parent = parents[call]
                if t_call(parent) != "put_warp" or call not in parent.args[:2]:
                    raise ValueError(f"{tag}:{call.lineno}: address_of is not a put_warp address")
            sites[tag, call.lineno, name, detail] += 1
    return sites


def table_sites(table):
    sites = Counter()
    section = table.read_text().split("## Additional calls in the A4 interface")[0]
    for line in section.splitlines():
        if not line.startswith("| `"):
            continue
        cells = line.split("|")
        name = None
        for op, tag, numbers in re.findall(r"`([\w(),]+)`|([DCL]) (\d+(?:, \d+)*)", cells[1]):
            if op:
                name = op
                continue
            detail = ""
            if name in {"ld", "st"}:
                matches = {text for mode, text in MODES.items()
                           if mode[0] == name and text in cells[2]}
                if len(matches) != 1:
                    raise ValueError(f"{tag} {numbers}: ambiguous or missing {name} mode in {cells[2]}")
                detail = matches.pop()
            if detail.startswith("system-scope") or name in {"wait_ge", "wait_ne"}:
                if "A8" not in cells[-2].strip().split(", "):
                    raise ValueError(f"{tag} {numbers}: missing A8 on {name}")
            sites.update((tag, int(n), name, detail) for n in numbers.split(", "))
    return sites


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="TileScale Git checkout containing the pin")
    parser.add_argument("--table", type=Path, default=DOCUMENT)
    args = parser.parse_args()
    source, table = source_sites(args.checkout), table_sites(args.table)
    if source != table:
        raise SystemExit(f"missing or misclassified: {dict(source-table)}\nextra: {dict(table-source)}")
    addresses = sum(n for (_, _, op, _), n in source.items() if op == "address_of")
    print(f"{sum(source.values())-addresses} listed calls and {addresses} put_warp address operands match {PIN}")


if __name__ == "__main__":
    main()
