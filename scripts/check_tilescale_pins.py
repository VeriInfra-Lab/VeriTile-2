#!/usr/bin/env python3
"""Guard the two-pin TileScale limit across the repository (DL-87, #2602).

Enforces the #2602 tier-A decision (Option C): the repository retains exactly
two pinned `tile-ai/tilescale` commits (`71e71457` for the 0.0.2 API /
examples / D1-D6 ports and `9ba8a605` for the DeepEP v1 intranode port) and
fails if a third TileScale pin appears anywhere across:
1. `scripts/gpurun/env.py` (`PINS` entries for TileScale environments);
2. `documents/dist/VersionTable.md` (TileScale main-table rows, GPU environment
   rows, and the `DL-87` / `#2602` declared-limit section);
3. `scripts/census/targets.tsv` (every `TileScale` row, allowing only the two
   approved pins plus the single documented excluded comparison commit
   `c0f80cc5`);
4. `experiments/interp_gpu/batches/*/batch.json` (`requires.env` entries for
   TileScale environments);
5. Every tracked text file containing TileScale commit references matching
   `(?:tile-ai/)?tilescale(?:\\.git)?(?:/(?:blob|tree|commit)/|@)<hex>`
   (including bare `tilescale@<hex>` and pip/requirements
   `tile-ai/tilescale.git@<sha>`), allowing the excluded comparison prefix
   `c0f80cc5` only on the documented DeepEP v2 census/inventory lines that
   already carry it.

Scope note: a bare SHA appearing in plain prose next to the word "TileScale"
(without a `tilescale@`, `tilescale.git@`, or URL path form) is not matched by
the regex check in step 5.
"""
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

ALLOWED_TILESCALE_PINS = (
    "71e71457d40ed6e6a2dad297936bfdbff21d104b",
    "9ba8a605d347f600a95d0275e2639cb00122c084",
)
ALLOWED_TILESCALE_ENVS = {
    "tilescale": "71e71457d40ed6e6a2dad297936bfdbff21d104b",
    "tilescale-deepep": "9ba8a605d347f600a95d0275e2639cb00122c084",
}
# Documented excluded DeepEP v2 comparison commit (neither a proof pin nor a GPU pin).
EXCLUDED_CENSUS_ONLY_PINS = {
    "c0f80cc5a5e386ae77075af9574701d3e0a99b00",
}
# Files whose DeepEP v2 comparison lines may carry the excluded c0f80cc5 prefix.
EXCLUDED_COMPARISON_REF_FILES = {
    Path("documents/census/MinimalSyntax.md"),
    Path("documents/dist/DeepEPInventory.md"),
}

VERSION_TABLE = Path("documents/dist/VersionTable.md")
GPURUN_ENV = Path("scripts/gpurun/env.py")
TARGETS_TSV = Path("scripts/census/targets.tsv")
BATCHES_DIR = Path("experiments/interp_gpu/batches")

TILESCALE_REF_RE = re.compile(
    r"(?:tile-ai/)?tilescale(?:\.git)?(?:/(?:blob|tree|commit)/|@)([0-9a-fA-F]{7,40})\b",
    re.IGNORECASE,
)
GIT_PIN_RE = re.compile(r"\bgit([0-9a-fA-F]{7,40})\b")
FULL_HEX_RE = re.compile(r"\b([0-9a-fA-F]{40})\b")

SKIP_DIRS = {".git", ".lake", "__pycache__", "node_modules"}
SKIP_SUFFIXES = {
    ".olean", ".ilean", ".c", ".o", ".a", ".so", ".dylib",
    ".png", ".jpg", ".jpeg", ".pdf", ".gz", ".zip", ".tar",
}


def resolve_allowed_pin(prefix):
    """Return the matching full allowed TileScale SHA, or None if not allowed."""
    low = prefix.lower()
    if len(low) < 7:
        return None
    matches = [sha for sha in ALLOWED_TILESCALE_PINS if sha.startswith(low)]
    return matches[0] if len(matches) == 1 else None


def is_excluded_comparison_pin(prefix):
    """Return True iff prefix matches a documented excluded comparison commit."""
    low = prefix.lower()
    if len(low) < 7:
        return False
    return any(sha.startswith(low) for sha in EXCLUDED_CENSUS_ONLY_PINS)


def extract_gpurun_pins(source_text):
    """Read PINS dict literal from scripts/gpurun/env.py without executing it."""
    tree = ast.parse(source_text)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PINS":
                    return ast.literal_eval(node.value)
    return {}


def parse_cells(line):
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def parse_tables(text):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if (
            lines[i].startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|\s*:?---", lines[i + 1])
        ):
            header = parse_cells(lines[i])
            j = i + 2
            rows = []
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(parse_cells(lines[j]))
                j += 1
            yield header, rows
            i = j
        else:
            i += 1


def iter_repo_files(root):
    """Yield repository files (tracked files via git when available, else rglob)."""
    root = Path(root)
    if (root / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            for rel_bytes in res.stdout.split(b"\x00"):
                if not rel_bytes:
                    continue
                rel = Path(rel_bytes.decode("utf-8", errors="surrogateescape"))
                p = root / rel
                if p.is_file() and p.suffix.lower() not in SKIP_SUFFIXES:
                    yield rel, p
            return
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() in SKIP_SUFFIXES:
            continue
        yield rel, p


def check_gpurun_env(root, errors):
    env_path = root / GPURUN_ENV
    if not env_path.is_file():
        errors.append(f"missing {GPURUN_ENV}")
        return set()
    pins = extract_gpurun_pins(env_path.read_text(encoding="utf-8"))
    if not pins:
        errors.append(f"{GPURUN_ENV}: could not parse PINS")
        return set()
    seen = set()
    for env_name, (_mod, pin_text, _exact) in pins.items():
        if "tilescale" not in env_name.lower():
            continue
        if env_name not in ALLOWED_TILESCALE_ENVS:
            errors.append(
                f"{GPURUN_ENV}: unexpected TileScale environment {env_name!r} "
                f"(pin {pin_text!r}); only {sorted(ALLOWED_TILESCALE_ENVS)} are allowed (#2602)"
            )
            continue
        m = GIT_PIN_RE.search(pin_text)
        if not m:
            errors.append(
                f"{GPURUN_ENV}: TileScale environment {env_name!r} has unparseable git pin {pin_text!r}"
            )
            continue
        resolved = resolve_allowed_pin(m.group(1))
        expected = ALLOWED_TILESCALE_ENVS[env_name]
        if resolved is None:
            errors.append(
                f"{GPURUN_ENV}: third TileScale pin {m.group(1)!r} in environment {env_name!r} (#2602)"
            )
        elif resolved != expected:
            errors.append(
                f"{GPURUN_ENV}: environment {env_name!r} pin {m.group(1)!r} does not match expected {expected[:8]}"
            )
        else:
            seen.add(resolved)
    for req_env in sorted(ALLOWED_TILESCALE_ENVS):
        if req_env not in pins:
            errors.append(f"{GPURUN_ENV}: missing required TileScale environment {req_env!r}")
    return seen


def check_version_table(root, errors):
    vt_path = root / VERSION_TABLE
    if not vt_path.is_file():
        errors.append(f"missing {VERSION_TABLE}")
        return set()
    vt_text = vt_path.read_text(encoding="utf-8")
    seen = set()

    # Verify the #2602 declared-limit section exists and names both pins, artefacts, and rationale.
    sec_match = re.search(
        r"^## Declared limit: two TileScale pins \(#2602\)\s*$(.*?)(?=^## |\Z)",
        vt_text,
        re.MULTILINE | re.DOTALL,
    )
    if not sec_match:
        errors.append(
            f"{VERSION_TABLE}: missing `## Declared limit: two TileScale pins (#2602)` section"
        )
    else:
        sec_text = sec_match.group(1)
        sec_tables = list(parse_tables(sec_text))
        limit_rows = next(
            (rows for hdr, rows in sec_tables if hdr == ["ID", "Limitation", "Class", "Rows", "State"]),
            None,
        )
        if not limit_rows:
            errors.append(
                f"{VERSION_TABLE}: `#2602` section missing declared-limit table "
                f"`| ID | Limitation | Class | Rows | State |`"
            )
        else:
            row_blob = " ".join(" ".join(r) for r in limit_rows)
            for token in ("DL-87", "71e71457", "9ba8a605", "c0f80cc5", "DeepEP", "tilescale-deepep", "check_tilescale_pins.py"):
                if token not in row_blob:
                    errors.append(
                        f"{VERSION_TABLE}: `#2602` declared-limit row missing required token {token!r}"
                    )

    tables = list(parse_tables(vt_text))
    main_rows = next((rows for hdr, rows in tables if hdr and hdr[0] == "Source"), [])
    for row in main_rows:
        if not row or not row[0].lower().startswith("tilescale"):
            continue
        for sha in FULL_HEX_RE.findall(" ".join(row[:3])):
            resolved = resolve_allowed_pin(sha)
            if resolved is None:
                errors.append(
                    f"{VERSION_TABLE}: third TileScale pin {sha!r} in row {row[0]!r} (#2602)"
                )
            else:
                seen.add(resolved)
        for m in GIT_PIN_RE.finditer(row[2] if len(row) > 2 else ""):
            resolved = resolve_allowed_pin(m.group(1))
            if resolved is None:
                errors.append(
                    f"{VERSION_TABLE}: third TileScale git pin {m.group(1)!r} in row {row[0]!r} (#2602)"
                )
            else:
                seen.add(resolved)

    env_rows = next((rows for hdr, rows in tables if hdr and hdr[0] == "Environment"), [])
    for row in env_rows:
        if not row:
            continue
        env_name = row[0].strip("`")
        if "tilescale" not in env_name.lower():
            continue
        if env_name not in ALLOWED_TILESCALE_ENVS:
            errors.append(
                f"{VERSION_TABLE}: unexpected TileScale GPU environment row {env_name!r} (#2602)"
            )
        for m in GIT_PIN_RE.finditer(" ".join(row)):
            resolved = resolve_allowed_pin(m.group(1))
            if resolved is None:
                errors.append(
                    f"{VERSION_TABLE}: third TileScale git pin {m.group(1)!r} in GPU env row {env_name!r} (#2602)"
                )
            else:
                seen.add(resolved)
    return seen


def check_targets_tsv(root, errors):
    tsv_path = root / TARGETS_TSV
    if not tsv_path.is_file():
        errors.append(f"missing {TARGETS_TSV}")
        return set()
    seen = set()
    for lineno, line in enumerate(tsv_path.read_text(encoding="utf-8").splitlines(), 1):
        if lineno == 1 or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        frontend, repo_url, commit = parts[1].strip(), parts[2].strip(), parts[3].strip()
        notes = parts[5].strip() if len(parts) > 5 else ""
        if frontend != "TileScale" and "tile-ai/tilescale" not in repo_url.lower():
            continue
        if not commit:
            continue
        resolved = resolve_allowed_pin(commit)
        if resolved is not None:
            seen.add(resolved)
        elif commit.lower() in EXCLUDED_CENSUS_ONLY_PINS and "census comparison outside the selected" in notes:
            continue
        else:
            errors.append(
                f"{TARGETS_TSV}:{lineno}: third TileScale pin {commit!r} (#2602)"
            )
    return seen


def check_batches(root, errors):
    bdir = root / BATCHES_DIR
    if not bdir.is_dir():
        return 0
    checked = 0
    for bj in sorted(bdir.glob("*/batch.json")):
        try:
            data = json.loads(bj.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{bj.relative_to(root)}: invalid JSON ({exc})")
            continue
        env = data.get("requires", {}).get("env")
        if isinstance(env, str) and "tilescale" in env.lower():
            checked += 1
            if env not in ALLOWED_TILESCALE_ENVS:
                errors.append(
                    f"{bj.relative_to(root)}: unexpected TileScale requires.env {env!r}; "
                    f"only {sorted(ALLOWED_TILESCALE_ENVS)} are allowed (#2602)"
                )
    return checked


def check_repo_refs(root, errors):
    seen = set()
    ref_count = 0
    for rel, path in iter_repo_files(root):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "tilescale" not in text.lower():
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in TILESCALE_REF_RE.finditer(line):
                ref_count += 1
                sha = m.group(1)
                resolved = resolve_allowed_pin(sha)
                if resolved is not None:
                    seen.add(resolved)
                elif (
                    is_excluded_comparison_pin(sha)
                    and rel in EXCLUDED_COMPARISON_REF_FILES
                    and "deepep_v2" in line.lower()
                ):
                    continue
                else:
                    errors.append(
                        f"{rel}:{lineno}: third TileScale pin {sha!r} in TileScale reference `{m.group(0)}` (#2602)"
                    )
    return seen, ref_count


def check(root=ROOT):
    """Return a list of error strings; empty means all checks passed."""
    root = Path(root)
    errors = []
    seen = set()
    seen |= check_gpurun_env(root, errors)
    seen |= check_version_table(root, errors)
    seen |= check_targets_tsv(root, errors)
    check_batches(root, errors)
    ref_seen, _ = check_repo_refs(root, errors)
    seen |= ref_seen
    for pin in ALLOWED_TILESCALE_PINS:
        if pin not in seen:
            errors.append(f"approved TileScale pin {pin[:8]} was not observed in repository sources")
    return errors


def main():
    errors = check(ROOT)
    if errors:
        for err in errors:
            print(f"error: {err}", file=sys.stderr)
        return 1
    _, ref_count = check_repo_refs(ROOT, [])
    batch_count = check_batches(ROOT, [])
    pins_short = ", ".join(p[:8] for p in ALLOWED_TILESCALE_PINS)
    print(
        f"[ok] TileScale two-pin guard (DL-87, #2602): only approved pins ({pins_short}) "
        f"present across {ref_count} TileScale reference(s), {batch_count} TileScale GPU batch(es), "
        f"{GPURUN_ENV}, {VERSION_TABLE}, and {TARGETS_TSV}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
