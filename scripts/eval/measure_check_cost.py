#!/usr/bin/env python3
"""Prospectively measure single-file Lean verification check time and peak RSS memory.

Runs `lake env lean <path>` under `/usr/bin/time -v` for a fixed, representative set
of repository modules spanning core libraries, distributed tutorials, MoE proofs,
TileLang, nanoGPT, equivalence proofs, and regressions, and records the measured
results to `experiments/eval/check_cost.json`.

Every number recorded by this script is measured directly from live Lean
invocations using prebuilt `.olean` dependencies (not a cold full-repo build).
No hostname, username, or local filesystem path is emitted.

Usage:
  python3 -B scripts/eval/measure_check_cost.py --write [--output PATH] [--root PATH]
  python3 -B scripts/eval/measure_check_cost.py --list-targets
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path("experiments/eval/check_cost.json")
TIME_BIN = "/usr/bin/time"

MEASUREMENT_METHOD = (
    "Single-file Lean elaboration & kernel checking via /usr/bin/time -v "
    "lake env lean <path> with prebuilt .olean dependencies (measuring isolated "
    "per-file wall-clock, user/sys CPU time, and Maximum resident set size in KiB); "
    "not a cold full-repo build."
)

# Representative single-file Lean check targets spanning all major repository areas.
# Each entry is (area, human-readable label, repo-relative path).
DEFAULT_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("VeriTile/Triton", "Triton correctness framework", "VeriTile/Triton/Correctness.lean"),
    ("VeriTile/Dist", "Distributed judgment core", "VeriTile/Dist/Judgment.lean"),
    ("VeriTile/TileLang", "TileLang erasure soundness", "VeriTile/TileLang/Erase.lean"),
    ("VeriTile/Equiv", "Equivalence fusion rules", "VeriTile/Equiv/Fusion.lean"),
    ("VeriTile/Equiv", "Chunked overlap equivalence", "VeriTile/Equiv/Chunked.lean"),
    ("VeriTile/Interp", "Checked quotation interpreter", "VeriTile/Interp/CheckedQuotation.lean"),
    ("bench/dist (tutorials)", "T01 notify-wait whole bridge", "bench/dist/tutorials/T01/Proofs/WholeBridge.lean"),
    ("bench/dist (tutorials)", "T06 inter-node reduce-scatter grid", "bench/dist/tutorials/T06/Proofs/WholeGrid.lean"),
    ("bench/dist (tutorials)", "T08 repaired ring GEMM-RS", "bench/dist/tutorials/T08/K21RepairedRing.lean"),
    ("bench/dist (MoE)", "D1 all_to_all_single_2d contract", "bench/dist/moe/all_to_all_single_2d/Contract.lean"),
    ("bench/dist (MoE)", "D4 moe_reduce_rs A2A consumer", "bench/dist/moe/moe_reduce_rs/Proofs/A2AConsumerImplements.lean"),
    ("bench/dist (MoE)", "D6 allgather_group_gemm launch", "bench/dist/moe/allgather_group_gemm/Proofs/Launch.lean"),
    ("bench/tilelang", "TileLang softmax reuse harness", "bench/tilelang/examples/softmax/Reuse.lean"),
    ("bench/nanogpt", "nanoGPT TileLang attention forward", "bench/nanogpt/attention/tilelang/Forward/Correct.lean"),
    ("bench/equiv", "GEMM warp-specialized equivalence", "bench/equiv/gemm_warp_specialized/Equiv.lean"),
    ("tests/lean", "Equivalence regression suite", "tests/lean/equiv/Regression.lean"),
)

_USER_TIME_RE = re.compile(r"^\s*User time \(seconds\):\s*([0-9]+(?:\.[0-9]+)?)\s*$", re.M)
_SYS_TIME_RE = re.compile(r"^\s*System time \(seconds\):\s*([0-9]+(?:\.[0-9]+)?)\s*$", re.M)
_MAX_RSS_RE = re.compile(r"^\s*Maximum resident set size \(kbytes\):\s*([0-9]+)\s*$", re.M)
_EXIT_STATUS_RE = re.compile(r"^\s*Exit status:\s*(-?[0-9]+)\s*$", re.M)


def parse_gnu_time_verbose(text: str, *, allow_nonzero_exit: bool = False) -> dict:
    """Parse GNU `/usr/bin/time -v` verbose statistics.

    Raises `ValueError` if any required field is missing, malformed, negative,
    or if `Exit status` is non-zero (unless `allow_nonzero_exit=True`).
    """
    m_user = _USER_TIME_RE.search(text)
    m_sys = _SYS_TIME_RE.search(text)
    m_rss = _MAX_RSS_RE.search(text)
    m_exit = _EXIT_STATUS_RE.search(text)

    missing = []
    if not m_user:
        missing.append("User time (seconds)")
    if not m_sys:
        missing.append("System time (seconds)")
    if not m_rss:
        missing.append("Maximum resident set size (kbytes)")
    if not m_exit:
        missing.append("Exit status")
    if missing:
        raise ValueError(
            "Malformed /usr/bin/time -v output: missing " + ", ".join(missing)
        )

    user_s = float(m_user.group(1))
    sys_s = float(m_sys.group(1))
    max_rss_kib = int(m_rss.group(1))
    exit_code = int(m_exit.group(1))

    if user_s < 0 or sys_s < 0 or max_rss_kib < 0:
        raise ValueError("Negative timing or RSS value in /usr/bin/time -v output")
    if exit_code != 0 and not allow_nonzero_exit:
        raise ValueError(
            f"Timed Lean command exited with non-zero status: {exit_code}"
        )

    return {
        "user_s": round(user_s, 2),
        "sys_s": round(sys_s, 2),
        "max_rss_kib": max_rss_kib,
        "exit_code": exit_code,
    }


def compute_summary(targets: list[dict]) -> dict:
    """Compute aggregate wall-clock and peak-RSS summary metrics over measured targets."""
    if not targets:
        raise ValueError("Cannot compute check-cost summary over an empty target list")
    walls = [float(t["wall_s"]) for t in targets]
    rss_mibs = [float(t["max_rss_mib"]) for t in targets]
    return {
        "target_count": len(targets),
        "total_wall_s": round(sum(walls), 3),
        "median_wall_s": round(statistics.median(walls), 3),
        "max_wall_s": round(max(walls), 3),
        "max_rss_mib": round(max(rss_mibs), 1),
        "median_rss_mib": round(statistics.median(rss_mibs), 1),
    }


def _get_cpu_model() -> str:
    """Return a sanitized CPU model string without hostnames, usernames, or paths."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        for pattern in (
            r"^model name\s*:\s*(.+)$",
            r"^Hardware\s*:\s*(.+)$",
            r"^Processor\s*:\s*(.+)$",
        ):
            m = re.search(pattern, text, re.M)
            if m and m.group(1).strip():
                return m.group(1).strip()
    fallback = platform.processor().strip()
    return fallback if fallback else "unknown"


def _get_mem_total_gib() -> float:
    """Return total system RAM in GiB (rounded to 0.1 GiB)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        text = meminfo.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^MemTotal:\s*(\d+)\s*kB$", text, re.M)
        if m:
            kib = int(m.group(1))
            if kib > 0:
                return round(kib / (1024.0 * 1024.0), 1)
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return round((pages * page_size) / float(1024 ** 3), 1)
        except (ValueError, OSError):
            pass
    raise RuntimeError("Unable to determine total system RAM")


def collect_environment() -> dict:
    """Collect sanitized machine and Lean-thread metadata (no hostnames/usernames/paths)."""
    raw_threads = os.environ.get("LEAN_NUM_THREADS", "").strip()
    lean_num_threads = int(raw_threads) if raw_threads.isdigit() else None
    load_1m = round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_model": _get_cpu_model(),
        "cpu_count": os.cpu_count() or 1,
        "mem_total_gib": _get_mem_total_gib(),
        "lean_num_threads": lean_num_threads,
        "load_avg_1m_start": load_1m,
    }


def _get_lean_version(root: Path) -> str:
    proc = subprocess.run(
        ["lean", "--version"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    first = proc.stdout.strip().splitlines()
    if not first:
        raise RuntimeError("`lean --version` returned empty output")
    return first[0].strip()


def _get_commit_sha(root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short=9", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _is_git_dirty(root: Path) -> bool:
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(proc.stdout.strip())


def measure_target(
    root: Path,
    area: str,
    label: str,
    rel_path: str,
    *,
    time_bin: str = TIME_BIN,
    runner=None,
) -> dict:
    """Measure a single Lean target via `/usr/bin/time -v lake env lean <rel_path>`."""
    target_path = root / rel_path
    if not target_path.is_file():
        raise FileNotFoundError(f"Target Lean file does not exist: {rel_path}")

    lean_cmd = ["lake", "env", "lean", rel_path]
    run_fn = runner or subprocess.run

    with tempfile.NamedTemporaryFile(
        prefix="veritile-time-", suffix=".txt", delete=False
    ) as tf:
        stats_path = Path(tf.name)

    try:
        full_cmd = [time_bin, "-v", "-o", str(stats_path), *lean_cmd]
        t0 = time.perf_counter()
        proc = run_fn(
            full_cmd,
            cwd=root,
            capture_output=True,
            text=True,
        )
        wall_s = round(time.perf_counter() - t0, 3)

        time_text = (
            stats_path.read_text(encoding="utf-8", errors="replace")
            if stats_path.is_file() and stats_path.stat().st_size > 0
            else (proc.stderr or "")
        )
    finally:
        stats_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"Check failed for {rel_path} (exit {proc.returncode}): {detail[:400]}"
        )

    parsed = parse_gnu_time_verbose(time_text, allow_nonzero_exit=False)
    max_rss_kib = parsed["max_rss_kib"]
    max_rss_mib = round(max_rss_kib / 1024.0, 1)

    return {
        "area": area,
        "label": label,
        "path": rel_path,
        "command": " ".join(lean_cmd),
        "wall_s": wall_s,
        "user_s": parsed["user_s"],
        "sys_s": parsed["sys_s"],
        "max_rss_kib": max_rss_kib,
        "max_rss_mib": max_rss_mib,
        "exit_code": parsed["exit_code"],
    }


def measure_all(
    root: Path = ROOT,
    targets: tuple[tuple[str, str, str], ...] = DEFAULT_TARGETS,
    *,
    time_bin: str = TIME_BIN,
    verbose: bool = True,
) -> dict:
    """Measure all configured Lean targets sequentially and return the full JSON payload."""
    if not Path(time_bin).is_file():
        raise FileNotFoundError(f"GNU time binary not found at {time_bin}")

    env_meta = collect_environment()
    commit = _get_commit_sha(root)
    dirty = _is_git_dirty(root)
    lean_version = _get_lean_version(root)
    recorded_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    measured: list[dict] = []
    for idx, (area, label, rel_path) in enumerate(targets, 1):
        if verbose:
            print(
                f"[{idx}/{len(targets)}] measuring {rel_path} ...",
                file=sys.stderr,
                flush=True,
            )
        rec = measure_target(root, area, label, rel_path, time_bin=time_bin)
        if verbose:
            print(
                f"    wall={rec['wall_s']:.3f}s user={rec['user_s']:.2f}s "
                f"sys={rec['sys_s']:.2f}s rss={rec['max_rss_mib']:.1f} MiB",
                file=sys.stderr,
                flush=True,
            )
        measured.append(rec)

    return {
        "schema_version": 1,
        "recording_policy": "prospective_measured",
        "recorded_utc": recorded_utc,
        "commit": commit,
        "dirty": dirty,
        "lean_version": lean_version,
        "measurement_method": MEASUREMENT_METHOD,
        "environment": env_meta,
        "targets": measured,
        "summary": compute_summary(measured),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write",
        action="store_true",
        help="run prospective measurements and write experiments/eval/check_cost.json",
    )
    parser.add_argument(
        "--list-targets",
        action="store_true",
        help="print the configured target list and exit",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output JSON path (defaults to <root>/experiments/eval/check_cost.json)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="repository root",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress per-target progress lines on stderr",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.list_targets:
        for area, label, rel_path in DEFAULT_TARGETS:
            print(f"{area}\t{label}\t{rel_path}")
        return 0

    payload = measure_all(root, verbose=not args.quiet)
    rendered = json.dumps(payload, indent=2, sort_keys=False) + "\n"

    if args.write:
        out_path = args.output if args.output is not None else (root / DEFAULT_OUTPUT)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        display = (
            out_path.relative_to(root) if out_path.is_relative_to(root) else out_path
        )
        print(f"wrote {display}")
        return 0

    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
