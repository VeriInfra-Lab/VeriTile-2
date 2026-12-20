#!/usr/bin/env python3
"""Measure cross-frontend specification and proof reuse between Triton and TileLang.

Scans tracked Lean modules dynamically from repository state using only the
Python standard library. Computes:
  1. Direct task-local shared `bench.*` module-import-closure reuse (shared
     specs, contracts, and Triton-side modules directly imported by the
     TileLang/TileScale side).
  2. Transitive `bench.*` module-import-closure reuse
     (`T_closure ∩ L_closure ∩ bench.*`).
  3. Transitive core library reuse (`T_closure ∩ L_closure ∩ VeriTile.*`),
     reported separately so library size never inflates benchmark percentages.
  4. Authoritative `#2312` Softmax reachable-theorem-line reuse from
     `bench/tilelang/examples/softmax/Reuse.lean`, read from the recorded
     output in `scripts/eval/reuse_lean_output.txt` (verified against live
     Lean via `--check-lean`) and reporting `pending #2312 landing` if
     `Reuse.lean` is absent.
  5. Summary of equivalence and cross-frontend bridge packages under `bench/equiv/`.

Usage:
  python3 -B scripts/eval/reuse_rate.py [--json] [--root PATH]
  python3 -B scripts/eval/reuse_rate.py --check-lean [--root PATH]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.]+)", re.M)
_MODIFIERS = (
    r"(?:@\[[^\]]*\]\s*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|partial|local|scoped)\s+)*"
)
THEOREM_RE = re.compile(rf"^\s*{_MODIFIERS}(theorem|lemma)\b", re.M)
DEF_RE = re.compile(
    rf"^\s*{_MODIFIERS}(def|abbrev|structure|inductive|class)\b", re.M
)
AXIOMS_CLEAN_RE = re.compile(r"^\s*#axiomsClean\b", re.M)
PRINT_TRUST_RE = re.compile(r"^\s*#print_trust_assumptions\b", re.M)

PR2312_REUSE_PATH = "bench/tilelang/examples/softmax/Reuse.lean"
PR2312_DIR = "bench/tilelang/examples/softmax"
REUSE_LEAN_OUTPUT_PATH = "scripts/eval/reuse_lean_output.txt"
REUSE_LEAN_OUTPUT_RE = re.compile(
    r"E\.4 softmax lemma lines: Triton (\d+), TileLang (\d+), shared (\d+), union (\d+)"
)


_OUTSIDE_RE = re.compile(r'/-|--[^\n]*|"(?:\\.|[^"\\])*"')
_BLOCK_RE = re.compile(r'/-|-/')


def _preserve_newlines(chunk: str) -> str:
    return "\n" * chunk.count("\n")


def strip_lean_comments(text: str) -> str:
    """Blank Lean comments (`--` and nested `/- -/`) and string contents.

    Preserves newlines so line counts and line-anchored regexes remain exact,
    and keeps string delimiters `""` so code lines containing strings stay non-blank.
    """
    out: list[str] = []
    pos = 0
    n = len(text)
    depth = 0
    while pos < n:
        if depth == 0:
            match = _OUTSIDE_RE.search(text, pos)
            if match is None:
                out.append(text[pos:])
                break
            start, end = match.span()
            if start > pos:
                out.append(text[pos:start])
            tok = match.group(0)
            if tok == "/-":
                depth = 1
                out.append("  ")
            elif tok.startswith("--"):
                out.append(" ")
            else:
                out.append('"' + _preserve_newlines(tok) + '"')
            pos = end
        else:
            match = _BLOCK_RE.search(text, pos)
            if match is None:
                out.append(_preserve_newlines(text[pos:]))
                break
            start, end = match.span()
            if start > pos:
                out.append(_preserve_newlines(text[pos:start]))
            if match.group(0) == "/-":
                depth += 1
            else:
                depth -= 1
            pos = end
    return "".join(out)


def list_lean_files(root: Path) -> list[str]:
    """Return sorted repo-relative POSIX paths of tracked `.lean` files.

    Uses `git ls-files` when `root` is a git worktree so untracked scratch files
    are excluded; falls back to a filtered filesystem walk for synthetic test dirs.
    """
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.lean"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        paths = [
            rel
            for rel in proc.stdout.split("\0")
            if rel and (root / rel).is_file()
        ]
        return sorted(paths)

    skip = {".git", ".lake", "__pycache__"}
    paths = []
    for path in root.rglob("*.lean"):
        rel = path.relative_to(root)
        if any(part in skip for part in rel.parts):
            continue
        if path.is_file():
            paths.append(rel.as_posix())
    return sorted(paths)


def module_name_of(rel_path: str) -> str:
    if not rel_path.endswith(".lean"):
        raise ValueError(f"not a Lean file: {rel_path}")
    return rel_path[: -len(".lean")].replace("/", ".")


def analyze_lean_file(path: Path) -> dict:
    """Compute line, declaration, directive, and import metrics for one Lean file."""
    raw = path.read_text(encoding="utf-8")
    stripped = strip_lean_comments(raw)
    raw_lines = raw.splitlines()
    stripped_lines = stripped.splitlines()
    return {
        "total_lines": len(raw_lines),
        "nonblank_lines": sum(1 for line in raw_lines if line.strip()),
        "code_lines": sum(1 for line in stripped_lines if line.strip()),
        "theorems": len(THEOREM_RE.findall(stripped)),
        "defs": len(DEF_RE.findall(stripped)),
        "axioms_clean": len(AXIOMS_CLEAN_RE.findall(stripped)),
        "print_trust": len(PRINT_TRUST_RE.findall(stripped)),
        "raw_imports": IMPORT_RE.findall(stripped),
    }


def build_module_index(root: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """Index all repository Lean modules with metrics and resolved repo imports."""
    rel_paths = list_lean_files(root)
    mod_to_rel: dict[str, str] = {}
    metrics: dict[str, dict] = {}
    for rel in rel_paths:
        mod = module_name_of(rel)
        mod_to_rel[mod] = rel
        info = analyze_lean_file(root / rel)
        info["path"] = rel
        metrics[mod] = info
    for mod, info in metrics.items():
        info["imports"] = [imp for imp in info["raw_imports"] if imp in mod_to_rel]
    return metrics, mod_to_rel


def transitive_closure(roots: set[str], metrics: dict[str, dict]) -> set[str]:
    seen = set(roots)
    stack = list(roots)
    while stack:
        cur = stack.pop()
        for nxt in metrics.get(cur, {}).get("imports", ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _mods_under(root: Path, paths: list[Path], mod_to_rel: dict[str, str]) -> set[str]:
    prefixes = []
    exact = set()
    for p in paths:
        if not p.exists():
            continue
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel.endswith(".lean"):
            exact.add(rel)
        elif p.is_dir():
            prefixes.append(rel.rstrip("/") + "/")
    found = set()
    for mod, rel in mod_to_rel.items():
        if rel in exact or any(rel.startswith(pref) for pref in prefixes):
            found.add(mod)
    return found


def _direct_parent_mods(root: Path, parent_dir: Path, mod_to_rel: dict[str, str]) -> set[str]:
    if not parent_dir.is_dir():
        return set()
    pref = parent_dir.relative_to(root).as_posix().rstrip("/") + "/"
    found = set()
    for mod, rel in mod_to_rel.items():
        if rel.startswith(pref) and "/" not in rel[len(pref) :]:
            found.add(mod)
    return found


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den > 0 else 0.0


def parse_reuse_lean_output(text: str) -> dict:
    """Parse the authoritative `E.4 softmax lemma lines:` print from `Reuse.lean`."""
    non_comment = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    matches = REUSE_LEAN_OUTPUT_RE.findall(non_comment)
    if len(matches) != 1:
        raise ValueError(
            "expected exactly one `E.4 softmax lemma lines: Triton <n>, TileLang <n>, "
            f"shared <n>, union <n>` line, found {len(matches)}"
        )
    triton, tilelang, shared, union = (int(v) for v in matches[0])
    if shared > triton or shared > tilelang or union != triton + tilelang - shared:
        raise ValueError(
            "inconsistent Reuse.lean counts: "
            f"Triton={triton}, TileLang={tilelang}, shared={shared}, union={union}"
        )
    return {
        "triton_lemma_lines": triton,
        "tilelang_lemma_lines": tilelang,
        "shared_lemma_lines": shared,
        "union_lemma_lines": union,
        "shared_of_tilelang_pct": _pct(shared, tilelang),
        "shared_of_union_pct": _pct(shared, union),
        "raw_line": (
            f"E.4 softmax lemma lines: Triton {triton}, TileLang {tilelang}, "
            f"shared {shared}, union {union}"
        ),
    }


def read_pr2312_reuse(
    root: Path, reuse_output_path: Path | None = None
) -> dict:
    """Read authoritative `#2312` `Reuse.lean` reachable-theorem-line counts.

    Returns `pending #2312 landing` if `bench/tilelang/examples/softmax/Reuse.lean`
    is absent from `root`. Otherwise parses the recorded verbatim output in
    `reuse_output_path` (defaulting to `<root>/scripts/eval/reuse_lean_output.txt`).
    """
    reuse_file = root / PR2312_REUSE_PATH
    if not reuse_file.is_file():
        return {
            "present": False,
            "status": "pending #2312 landing",
            "reuse_file": PR2312_REUSE_PATH,
            "output_file": REUSE_LEAN_OUTPUT_PATH,
            "triton_lemma_lines": None,
            "tilelang_lemma_lines": None,
            "shared_lemma_lines": None,
            "union_lemma_lines": None,
            "shared_of_tilelang_pct": None,
            "shared_of_union_pct": None,
            "raw_line": None,
        }
    out_path = (
        reuse_output_path
        if reuse_output_path is not None
        else (root / REUSE_LEAN_OUTPUT_PATH)
    )
    if not out_path.is_file():
        raise FileNotFoundError(
            f"missing recorded Reuse.lean output file: {out_path}"
        )
    parsed = parse_reuse_lean_output(out_path.read_text(encoding="utf-8"))
    return {
        "present": True,
        "status": "landed",
        "reuse_file": PR2312_REUSE_PATH,
        "output_file": REUSE_LEAN_OUTPUT_PATH,
        **parsed,
    }


def check_reuse_lean(
    root: Path = ROOT,
    reuse_output_path: Path | None = None,
    runner=subprocess.run,
) -> tuple[int, str]:
    """Run `lake env lean` on `Reuse.lean` and verify its 4 integers match the recorded file."""
    try:
        expected = read_pr2312_reuse(root, reuse_output_path=reuse_output_path)
    except (FileNotFoundError, ValueError) as exc:
        return 1, f"failed to read recorded Reuse.lean output: {exc}\n"
    if not expected["present"]:
        return 1, f"missing {PR2312_REUSE_PATH}\n"

    proc = runner(
        ["lake", "env", "lean", PR2312_REUSE_PATH],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return (
            1,
            f"lake env lean {PR2312_REUSE_PATH} failed (exit {proc.returncode}):\n"
            f"{proc.stdout}{proc.stderr}",
        )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    try:
        live = parse_reuse_lean_output(combined)
    except ValueError as exc:
        return 1, f"failed to parse live Reuse.lean output: {exc}\n"

    keys = (
        "triton_lemma_lines",
        "tilelang_lemma_lines",
        "shared_lemma_lines",
        "union_lemma_lines",
    )
    if tuple(live[k] for k in keys) != tuple(expected[k] for k in keys):
        return (
            1,
            f"Reuse.lean output mismatch against {expected['output_file']}:\n"
            f"  recorded: {expected['raw_line']}\n"
            f"  live:     {live['raw_line']}\n",
        )
    return 0, f"Reuse.lean output matches {expected['output_file']}: {live['raw_line']}\n"


def _measure_pair(
    name: str,
    family: str,
    triton_label: str,
    tilelang_label: str,
    triton_roots: set[str],
    tilelang_roots: set[str],
    parent_shared_candidates: set[str],
    metrics: dict[str, dict],
) -> dict:
    t_closure = transitive_closure(triton_roots, metrics)
    l_closure = transitive_closure(tilelang_roots, metrics)

    direct_l_imports = {
        imp
        for mod in tilelang_roots
        for imp in metrics.get(mod, {}).get("imports", ())
    }
    direct_shared_bench = {
        mod
        for mod in direct_l_imports
        if mod in t_closure and mod.startswith("bench.") and mod not in tilelang_roots
    } | {
        mod
        for mod in parent_shared_candidates
        if mod in t_closure and mod in l_closure and mod not in tilelang_roots
    }
    trans_shared_bench = {
        mod
        for mod in (t_closure & l_closure)
        if mod.startswith("bench.") and mod not in tilelang_roots
    }
    shared_veritile = {
        mod for mod in (t_closure & l_closure) if mod.startswith("VeriTile.")
    }

    triton_code_lines = sum(metrics[m]["code_lines"] for m in triton_roots)
    triton_theorems = sum(metrics[m]["theorems"] for m in triton_roots)
    tilelang_code_lines = sum(metrics[m]["code_lines"] for m in tilelang_roots)
    tilelang_theorems = sum(metrics[m]["theorems"] for m in tilelang_roots)

    direct_shared_lines = sum(metrics[m]["code_lines"] for m in direct_shared_bench)
    direct_shared_theorems = sum(metrics[m]["theorems"] for m in direct_shared_bench)

    trans_shared_lines = sum(metrics[m]["code_lines"] for m in trans_shared_bench)
    trans_shared_theorems = sum(metrics[m]["theorems"] for m in trans_shared_bench)

    shared_vt_lines = sum(metrics[m]["code_lines"] for m in shared_veritile)
    shared_vt_theorems = sum(metrics[m]["theorems"] for m in shared_veritile)

    return {
        "name": name,
        "family": family,
        "status": "landed",
        "present": True,
        "triton_label": triton_label,
        "tilelang_label": tilelang_label,
        "triton_files": len(triton_roots),
        "triton_code_lines": triton_code_lines,
        "triton_theorems": triton_theorems,
        "tilelang_files": len(tilelang_roots),
        "tilelang_code_lines": tilelang_code_lines,
        "tilelang_theorems": tilelang_theorems,
        "direct_shared_bench_mods": sorted(direct_shared_bench),
        "direct_shared_lines": direct_shared_lines,
        "direct_shared_theorems": direct_shared_theorems,
        "tilelang_direct_line_share_pct": _pct(
            direct_shared_lines, direct_shared_lines + tilelang_code_lines
        ),
        "tilelang_direct_thm_share_pct": _pct(
            direct_shared_theorems, direct_shared_theorems + tilelang_theorems
        ),
        "trans_shared_bench_mods": sorted(trans_shared_bench),
        "trans_shared_bench_lines": trans_shared_lines,
        "trans_shared_bench_theorems": trans_shared_theorems,
        "tilelang_trans_bench_line_share_pct": _pct(
            trans_shared_lines, trans_shared_lines + tilelang_code_lines
        ),
        "shared_veritile_mods": sorted(shared_veritile),
        "shared_veritile_mod_count": len(shared_veritile),
        "shared_veritile_lines": shared_vt_lines,
        "shared_veritile_theorems": shared_vt_theorems,
    }


def _discover_nanogpt_pairs(
    root: Path, metrics: dict[str, dict], mod_to_rel: dict[str, str]
) -> list[dict]:
    nanogpt_root = root / "bench/nanogpt"
    if not nanogpt_root.is_dir():
        return []
    candidates: list[tuple[str, Path]] = []
    for task_dir in sorted(nanogpt_root.iterdir()):
        if not task_dir.is_dir():
            continue
        if (task_dir / "triton").is_dir() or (task_dir / "triton_dist").is_dir():
            candidates.append((task_dir.name, task_dir))
        else:
            for sub in sorted(task_dir.iterdir()):
                if sub.is_dir() and (
                    (sub / "triton").is_dir() or (sub / "triton_dist").is_dir()
                ):
                    candidates.append((f"{task_dir.name}/{sub.name}", sub))

    pairs = []
    for name, base in candidates:
        tri_name = "triton" if (base / "triton").is_dir() else "triton_dist"
        tl_name = "tilelang" if (base / "tilelang").is_dir() else "tilescale"
        if not (base / tl_name).is_dir():
            continue
        t_roots = _mods_under(root, [base / tri_name], mod_to_rel)
        l_roots = _mods_under(root, [base / tl_name], mod_to_rel)
        if not t_roots or not l_roots:
            continue
        parent_shared = _direct_parent_mods(root, base, mod_to_rel)
        pairs.append(
            _measure_pair(
                name=f"nanogpt/{name}",
                family="nanoGPT",
                triton_label=tri_name,
                tilelang_label=tl_name,
                triton_roots=t_roots,
                tilelang_roots=l_roots,
                parent_shared_candidates=parent_shared,
                metrics=metrics,
            )
        )
    return pairs


def _discover_example_pairs(
    root: Path, metrics: dict[str, dict], mod_to_rel: dict[str, str]
) -> list[dict]:
    reuse_mod = module_name_of(PR2312_REUSE_PATH)
    specs: list[tuple[str, tuple[str, ...], str, set[str]]] = [
        (
            "examples/elementwise",
            ("VectorAdd", "FusedSiLU", "FusedSwiglu"),
            "bench/tilelang/examples/elementwise",
            set(),
        ),
        (
            "examples/logsumexp",
            ("StableLogSumExp",),
            "bench/tilelang/examples/logsumexp",
            set(),
        ),
        (
            "examples/reduce",
            ("RowWiseSum", "RowWiseMax"),
            "bench/tilelang/examples/reduce",
            set(),
        ),
        # Module-import-closure pair for examples/softmax, excluding Reuse.lean
        # (which is the #2312 reachable-theorem measurement harness reported separately).
        (
            "examples/softmax",
            ("SoftmaxStable", "OnlineSoftmax"),
            PR2312_DIR,
            {reuse_mod},
        ),
        (
            "examples/welford",
            ("Welford",),
            "bench/tilelang/examples/welford",
            set(),
        ),
    ]

    pairs: list[dict] = []
    for name, triton_examples, tl_rel, excluded_tl_mods in specs:
        tl_dir = root / tl_rel
        tri_dirs = [
            root / "bench/examples" / ex
            for ex in triton_examples
            if (root / "bench/examples" / ex).is_dir()
        ]
        if not tl_dir.is_dir() or not tri_dirs:
            continue
        l_roots = _mods_under(root, [tl_dir], mod_to_rel) - excluded_tl_mods
        t_roots = _mods_under(root, tri_dirs, mod_to_rel)
        if not t_roots or not l_roots:
            continue
        for mod in list(l_roots):
            for imp in metrics.get(mod, {}).get("imports", ()):
                if imp.startswith("bench.examples."):
                    t_roots.add(imp)
        pairs.append(
            _measure_pair(
                name=name,
                family="Examples",
                triton_label="triton",
                tilelang_label="tilelang",
                triton_roots=t_roots,
                tilelang_roots=l_roots,
                parent_shared_candidates=set(),
                metrics=metrics,
            )
        )

    return pairs


def _discover_moe_pairs(
    root: Path, metrics: dict[str, dict], mod_to_rel: dict[str, str]
) -> list[dict]:
    tl_moe = root / "bench/tilelang/moe"
    dist_moe = root / "bench/dist/moe"
    if not tl_moe.is_dir() or not dist_moe.is_dir():
        return []
    bases = sorted(
        {
            d.name[: -len("_proof")] if d.name.endswith("_proof") else d.name
            for d in tl_moe.iterdir()
            if d.is_dir()
        }
    )
    pairs = []
    for base in bases:
        tri_dir = dist_moe / base
        if not tri_dir.is_dir():
            continue
        tl_dirs = [
            p
            for p in (tl_moe / base, tl_moe / f"{base}_proof")
            if p.is_dir()
        ]
        t_roots = _mods_under(root, [tri_dir], mod_to_rel)
        l_roots = _mods_under(root, tl_dirs, mod_to_rel)
        if not t_roots or not l_roots:
            continue
        pairs.append(
            _measure_pair(
                name=f"moe/{base}",
                family="MoE",
                triton_label="triton_dist",
                tilelang_label="tilescale",
                triton_roots=t_roots,
                tilelang_roots=l_roots,
                parent_shared_candidates=set(),
                metrics=metrics,
            )
        )
    return pairs


def _discover_overlap_pairs(
    root: Path, metrics: dict[str, dict], mod_to_rel: dict[str, str]
) -> list[dict]:
    specs = [
        (
            "overlap/allgather_gemm",
            [root / "bench/dist/tutorials/T07"],
            [
                root / "bench/tilelang/overlap/allgather_gemm",
                root / "bench/tilelang/overlap/allgather_gemm_proof",
            ],
        ),
        (
            "overlap/gemm_reducescatter",
            [root / "bench/dist/tutorials/T08"],
            [
                root / "bench/tilelang/overlap/gemm_reducescatter",
                root / "bench/tilelang/overlap/gemm_reducescatter_proof",
            ],
        ),
    ]
    pairs = []
    for name, tri_dirs, tl_dirs in specs:
        t_roots = _mods_under(root, tri_dirs, mod_to_rel)
        l_roots = _mods_under(root, tl_dirs, mod_to_rel)
        if not t_roots or not l_roots:
            continue
        pairs.append(
            _measure_pair(
                name=name,
                family="Overlap",
                triton_label="triton_dist",
                tilelang_label="tilelang/tilescale",
                triton_roots=t_roots,
                tilelang_roots=l_roots,
                parent_shared_candidates=set(),
                metrics=metrics,
            )
        )
    return pairs


def _summarize_equiv_package(
    name: str,
    rel_path: str,
    pkg_dir: Path,
    root: Path,
    metrics: dict[str, dict],
    mod_to_rel: dict[str, str],
) -> dict | None:
    mods = _mods_under(root, [pkg_dir], mod_to_rel)
    if not mods:
        return None
    direct_imports = {
        imp
        for m in mods
        for imp in metrics[m]["imports"]
    }
    is_cross_frontend = any(
        imp.startswith(
            (
                "VeriTile.Equiv.CrossFrontend",
                "bench.tilelang.",
            )
        )
        for imp in direct_imports
    )
    return {
        "name": name,
        "path": rel_path,
        "kind": "cross-frontend" if is_cross_frontend else "optimization/single-frontend",
        "files": len(mods),
        "code_lines": sum(metrics[m]["code_lines"] for m in mods),
        "theorems": sum(metrics[m]["theorems"] for m in mods),
        "defs": sum(metrics[m]["defs"] for m in mods),
    }


def _discover_equiv_packages(
    root: Path, metrics: dict[str, dict], mod_to_rel: dict[str, str]
) -> list[dict]:
    packages: list[dict] = []
    equiv_root = root / "bench/equiv"
    if equiv_root.is_dir():
        for sub in sorted(equiv_root.iterdir()):
            if not sub.is_dir():
                continue
            pkg = _summarize_equiv_package(
                sub.name, f"bench/equiv/{sub.name}", sub, root, metrics, mod_to_rel
            )
            if pkg is not None:
                packages.append(pkg)

    nanogpt_equiv = root / "bench/nanogpt/equiv"
    if nanogpt_equiv.is_dir():
        pkg = _summarize_equiv_package(
            "bench/nanogpt/equiv",
            "bench/nanogpt/equiv",
            nanogpt_equiv,
            root,
            metrics,
            mod_to_rel,
        )
        if pkg is not None:
            packages.append(pkg)

    return packages


def collect_reuse(
    root: Path = ROOT,
    module_index: tuple[dict[str, dict], dict[str, str]] | None = None,
    reuse_output_path: Path | None = None,
) -> dict:
    """Collect all cross-frontend reuse metrics from repository state."""
    metrics, mod_to_rel = (
        module_index if module_index is not None else build_module_index(root)
    )
    nanogpt_pairs = _discover_nanogpt_pairs(root, metrics, mod_to_rel)
    example_pairs = _discover_example_pairs(root, metrics, mod_to_rel)
    moe_pairs = _discover_moe_pairs(root, metrics, mod_to_rel)
    overlap_pairs = _discover_overlap_pairs(root, metrics, mod_to_rel)
    pairs = nanogpt_pairs + example_pairs + moe_pairs + overlap_pairs
    pr2312 = read_pr2312_reuse(root, reuse_output_path=reuse_output_path)

    # Deduplicated union totals across all landed pairs (no double-counting).
    all_direct_shared = set()
    all_trans_shared_bench = set()
    all_shared_vt = set()
    for p in pairs:
        all_direct_shared.update(p["direct_shared_bench_mods"])
        all_trans_shared_bench.update(p["trans_shared_bench_mods"])
        all_shared_vt.update(p["shared_veritile_mods"])

    triton_files_total = sum(p["triton_files"] for p in pairs)
    triton_lines_total = sum(p["triton_code_lines"] for p in pairs)
    triton_thms_total = sum(p["triton_theorems"] for p in pairs)
    tilelang_files_total = sum(p["tilelang_files"] for p in pairs)
    tilelang_lines_total = sum(p["tilelang_code_lines"] for p in pairs)
    tilelang_thms_total = sum(p["tilelang_theorems"] for p in pairs)

    dedup_direct_lines = sum(metrics[m]["code_lines"] for m in all_direct_shared)
    dedup_direct_thms = sum(metrics[m]["theorems"] for m in all_direct_shared)
    dedup_trans_lines = sum(metrics[m]["code_lines"] for m in all_trans_shared_bench)
    dedup_trans_thms = sum(metrics[m]["theorems"] for m in all_trans_shared_bench)
    dedup_vt_lines = sum(metrics[m]["code_lines"] for m in all_shared_vt)
    dedup_vt_thms = sum(metrics[m]["theorems"] for m in all_shared_vt)

    equiv_packages = _discover_equiv_packages(root, metrics, mod_to_rel)

    return {
        "formula": {
            "tilelang_direct_line_share_pct": (
                "100 * direct_shared_lines / (direct_shared_lines + tilelang_code_lines)"
            ),
            "tilelang_direct_thm_share_pct": (
                "100 * direct_shared_theorems / (direct_shared_theorems + tilelang_theorems)"
            ),
            "tilelang_trans_bench_line_share_pct": (
                "100 * trans_shared_bench_lines / (trans_shared_bench_lines + tilelang_code_lines)"
            ),
            "notes": (
                "Module-import-closure metrics over tracked Lean files; direct shared "
                "bench modules are strictly disjoint from TileLang-side modules and "
                "shared VeriTile.* core library modules are tracked separately. "
                "Distinct from #2312 Reuse.lean's reachable-theorem-line metric."
            ),
        },
        "landed_pair_count": len(pairs),
        "pairs": pairs,
        "pr2312_softmax": pr2312,
        "totals": {
            "landed_pairs": len(pairs),
            "triton_files": triton_files_total,
            "triton_code_lines": triton_lines_total,
            "triton_theorems": triton_thms_total,
            "tilelang_files": tilelang_files_total,
            "tilelang_code_lines": tilelang_lines_total,
            "tilelang_theorems": tilelang_thms_total,
            "direct_shared_bench_mod_count": len(all_direct_shared),
            "direct_shared_lines": dedup_direct_lines,
            "direct_shared_theorems": dedup_direct_thms,
            "tilelang_direct_line_share_pct": _pct(
                dedup_direct_lines, dedup_direct_lines + tilelang_lines_total
            ),
            "tilelang_direct_thm_share_pct": _pct(
                dedup_direct_thms, dedup_direct_thms + tilelang_thms_total
            ),
            "trans_shared_bench_mod_count": len(all_trans_shared_bench),
            "trans_shared_bench_lines": dedup_trans_lines,
            "trans_shared_bench_theorems": dedup_trans_thms,
            "tilelang_trans_bench_line_share_pct": _pct(
                dedup_trans_lines, dedup_trans_lines + tilelang_lines_total
            ),
            "shared_veritile_mod_count": len(all_shared_vt),
            "shared_veritile_lines": dedup_vt_lines,
            "shared_veritile_theorems": dedup_vt_thms,
        },
        "equiv_packages": equiv_packages,
    }


def format_summary(data: dict) -> str:
    lines = [
        f"Cross-frontend reuse across {data['landed_pair_count']} landed Triton/TileLang pairs:",
        f"{'Pair':30s} {'DirShL':>7s} {'TLCode':>7s} {'Dir%':>6s} {'TrShL':>7s} {'ShVT':>5s}",
    ]
    for p in data["pairs"]:
        lines.append(
            f"{p['name']:30s} {p['direct_shared_lines']:7d} {p['tilelang_code_lines']:7d} "
            f"{p['tilelang_direct_line_share_pct']:5.1f}% {p['trans_shared_bench_lines']:7d} "
            f"{p['shared_veritile_mod_count']:5d}"
        )
    t = data["totals"]
    lines.append(
        f"{'TOTAL (dedup shared)':30s} {t['direct_shared_lines']:7d} {t['tilelang_code_lines']:7d} "
        f"{t['tilelang_direct_line_share_pct']:5.1f}% {t['trans_shared_bench_lines']:7d} "
        f"{t['shared_veritile_mod_count']:5d}"
    )
    pr = data["pr2312_softmax"]
    if pr["present"]:
        lines.append(
            f"#2312 softmax ({pr['reuse_file']}): {pr['raw_line']} "
            f"({pr['shared_of_tilelang_pct']:.1f}% of TileLang, "
            f"{pr['shared_of_union_pct']:.1f}% of union)"
        )
    else:
        lines.append(f"#2312 softmax ({pr['reuse_file']}): {pr['status']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="emit JSON payload")
    parser.add_argument(
        "--check-lean",
        action="store_true",
        help="run `lake env lean` on Reuse.lean and assert its 4 integers match scripts/eval/reuse_lean_output.txt",
    )
    parser.add_argument(
        "--reuse-output",
        type=Path,
        default=None,
        help="override path to recorded Reuse.lean output file",
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.check_lean:
        rc, msg = check_reuse_lean(root, reuse_output_path=args.reuse_output)
        stream = sys.stdout if rc == 0 else sys.stderr
        stream.write(msg)
        return rc
    data = collect_reuse(root, reuse_output_path=args.reuse_output)
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=False))
    else:
        print(format_summary(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
