#!/usr/bin/env python3
"""Development-side judge for GPU batch `moe-coop-launch-003` (Ticket #1922; Refs #1698, #1909).

Reads a completed `results/moe-coop-launch-003/` bundle from `gpu-results` (or a
local directory), verifies protocol completion and exact functional outputs
against closed forms, and checks that every rank and every repeat recorded
cooperative-launch selection (`support_launch_cooperative_grid == 1`,
`options_has_coop_true == 1`, `kw_launch_cooperative_grid == 1`, non-zero
compiled cooperative flag when exposed, and Pattern-B `kw_use_cooperative == 1`
for D6). This batch records launch selection only; it does not measure residency
or the ordering meaning of the grid barrier.

Usage:
    PYTHONPATH=scripts python3 experiments/interp_gpu/batches/moe-coop-launch-003/judge.py <bundle-dir>
"""
import argparse
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpurun.platform_facts import a8_link_failures  # noqa: E402
from interp import tensorfile  # noqa: E402

BATCH_DIR = Path(__file__).resolve().parent


def _unpack_int32(tensor):
    if tensor.dtype != "int32":
        raise ValueError(f"expected int32 tensor, got {tensor.dtype}")
    count = len(tensor.data) // 4
    return list(struct.unpack(f"<{count}i", tensor.data))


def _unpack_int64(tensor):
    if tensor.dtype != "int64":
        raise ValueError(f"expected int64 tensor, got {tensor.dtype}")
    count = len(tensor.data) // 8
    return list(struct.unpack(f"<{count}q", tensor.data))


def _bf16_to_float(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def _fp16_to_float(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def _unpack_bf16_rows(tensor, nrows, ncols):
    if tensor.dtype != "bf16" or list(tensor.shape) != [nrows, ncols]:
        raise ValueError(f"expected bf16 [{nrows}, {ncols}], got {tensor.dtype} {tensor.shape}")
    words = struct.unpack(f"<{nrows * ncols}H", tensor.data)
    return [[_bf16_to_float(words[r * ncols + c]) for c in range(ncols)] for r in range(nrows)]


def _unpack_fp16_rows(tensor, nrows, ncols):
    if tensor.dtype != "fp16" or list(tensor.shape) != [nrows, ncols]:
        raise ValueError(f"expected fp16 [{nrows}, {ncols}], got {tensor.dtype} {tensor.shape}")
    words = struct.unpack(f"<{nrows * ncols}H", tensor.data)
    return [[_fp16_to_float(words[r * ncols + c]) for c in range(ncols)] for r in range(nrows)]


def expected_d2_exchanged(rank, ranks, ne, tokens_per_split, token_len):
    """Exact expected bf16 output rows on receiver `rank` for repaired D2 V1 (`rank_in_row=True`)."""
    rows = []
    for e in range(ne):
        for sender in range(ranks):
            sender_base = (sender + 1) * 16
            src_start = (rank * ne + e) * tokens_per_split
            for offset in range(tokens_per_split):
                val = float(sender_base + src_start + offset)
                rows.append([val] * token_len)
    return rows


def expected_d6_copied(rank, rows, k_dim):
    base = (rank + 1) * 16
    return [[float(base + i)] * k_dim for i in range(rows)]


def expected_d6_barrier(rank, ranks):
    return [1 if j == rank else 0 for j in range(ranks)]


def _check_launch_mode(values, *, test_id, rank, ranks, expect_use_coop, expect_grid_x):
    errors = []
    if len(values) != 10:
        return [f"{test_id} rank {rank}: expected 10 launch_mode ints, got {len(values)}"]
    r, w, major, minor, sup, opt, kw_coop, kw_use, grid_x, comp_coop = values
    if r != rank or w != ranks:
        errors.append(f"{test_id} rank {rank}: rank/world mismatch ({r}, {w}) != ({rank}, {ranks})")
    if (major, minor) < (3, 3):
        errors.append(f"{test_id} rank {rank}: triton version {major}.{minor} < 3.3 (non-cooperative fallback)")
    if sup != 1:
        errors.append(f"{test_id} rank {rank}: support_launch_cooperative_grid={sup} != 1")
    if opt != 1:
        errors.append(f"{test_id} rank {rank}: launch_cooperative_grid_options missing launch_cooperative_grid=True")
    if kw_coop != 1:
        errors.append(f"{test_id} rank {rank}: observed kwarg launch_cooperative_grid={kw_coop} != 1")
    if kw_use != expect_use_coop:
        errors.append(f"{test_id} rank {rank}: observed kwarg use_cooperative={kw_use} != {expect_use_coop}")
    if grid_x != expect_grid_x:
        errors.append(f"{test_id} rank {rank}: observed grid_x={grid_x} != {expect_grid_x}")
    if comp_coop == 0:
        errors.append(f"{test_id} rank {rank}: compiled metadata.launch_cooperative_grid is False")
    elif comp_coop not in (-1, 1):
        errors.append(f"{test_id} rank {rank}: invalid compiled_coop sentinel {comp_coop}")
    return errors


def _load_rank_output(test_dir, rank, name, sha):
    path = test_dir / "out" / f"rank{rank}" / name / f"{sha}.tensor"
    if not path.is_file():
        raise FileNotFoundError(f"missing output tensor {path}")
    return tensorfile.read(path)


def judge_bundle(bundle_dir, batch_dir=BATCH_DIR):
    """Judge a completed `moe-coop-launch-003` result bundle. Returns (ok, report_dict)."""
    bundle = Path(bundle_dir)
    batch = json.loads((Path(batch_dir) / "batch.json").read_text())
    errors = []
    tests_report = {}

    if not (bundle / "DONE").is_file():
        errors.append("bundle missing DONE marker")
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        errors.append("bundle missing manifest.json")
    else:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("batch_id") != batch["batch_id"]:
            errors.append(f"manifest batch_id {manifest.get('batch_id')!r} != {batch['batch_id']!r}")

    for test in batch["tests"]:
        tid = test["id"]
        ranks = test["ranks"]
        launch = test["launch"]
        test_dir = bundle / tid
        meta_path = test_dir / "meta.json"
        t_errors = []
        observed_modes = {}

        if not meta_path.is_file():
            t_errors.append(f"{tid}: missing meta.json")
            errors.extend(t_errors)
            tests_report[tid] = {"ok": False, "errors": t_errors}
            continue

        meta = json.loads(meta_path.read_text())
        if meta.get("status") != "ok":
            t_errors.append(f"{tid}: status={meta.get('status')!r} != 'ok'")
        else:
            t_errors.extend(f"{tid}: {msg}" for msg in a8_link_failures(batch, test, meta))
        if meta.get("ranks") != ranks:
            t_errors.append(f"{tid}: ranks={meta.get('ranks')!r} != {ranks}")
        if meta.get("launcher") != test["launcher"]:
            t_errors.append(f"{tid}: launcher={meta.get('launcher')!r} != {test['launcher']!r}")

        runs = meta.get("runs", [])
        if len(runs) != test["repeats"]:
            t_errors.append(f"{tid}: {len(runs)} run(s) != expected repeats {test['repeats']}")

        for run_idx, rec in enumerate(runs):
            if rec.get("status") != "ok":
                t_errors.append(f"{tid} repeat {run_idx}: status={rec.get('status')!r} != 'ok'")
                continue
            rank_status = rec.get("rank_status", [])
            if list(rank_status) != ["ok"] * ranks:
                t_errors.append(f"{tid} repeat {run_idx}: rank_status={rank_status!r} != ['ok']*{ranks}")
                continue
            outs = rec.get("outputs", {})
            for r in range(ranks):
                lm_key = f"rank{r}/launch_mode"
                if lm_key not in outs:
                    t_errors.append(f"{tid} repeat {run_idx}: missing {lm_key}")
                    continue
                lm_vals = _unpack_int32(_load_rank_output(test_dir, r, "launch_mode", outs[lm_key]))
                observed_modes[f"repeat{run_idx}/rank{r}"] = lm_vals
                if tid == "d2_v1/coop_launch":
                    t_errors.extend(_check_launch_mode(
                        lm_vals, test_id=tid, rank=r, ranks=ranks,
                        expect_use_coop=-1, expect_grid_x=int(launch["grid_size"]),
                    ))
                    ex_key = f"rank{r}/exchanged"
                    if ex_key not in outs:
                        t_errors.append(f"{tid} repeat {run_idx}: missing {ex_key}")
                    else:
                        nrows = ranks * int(launch["ne"]) * int(launch["tokens_per_split"])
                        ncols = int(launch["token_len"])
                        got = _unpack_bf16_rows(_load_rank_output(test_dir, r, "exchanged", outs[ex_key]), nrows, ncols)
                        exp = expected_d2_exchanged(r, ranks, int(launch["ne"]), int(launch["tokens_per_split"]), ncols)
                        if got != exp:
                            t_errors.append(f"{tid} repeat {run_idx} rank {r}: exchanged tensor mismatch")
                elif tid == "d6_copy_barrier/coop_launch":
                    t_errors.extend(_check_launch_mode(
                        lm_vals, test_id=tid, rank=r, ranks=ranks,
                        expect_use_coop=1, expect_grid_x=16,
                    ))
                    cp_key = f"rank{r}/copied"
                    bar_key = f"rank{r}/barrier"
                    if cp_key not in outs or bar_key not in outs:
                        t_errors.append(f"{tid} repeat {run_idx}: missing copied or barrier for rank {r}")
                    else:
                        nrows = int(launch["rows"])
                        ncols = int(launch["K"])
                        got_cp = _unpack_fp16_rows(_load_rank_output(test_dir, r, "copied", outs[cp_key]), nrows, ncols)
                        exp_cp = expected_d6_copied(r, nrows, ncols)
                        if got_cp != exp_cp:
                            t_errors.append(f"{tid} repeat {run_idx} rank {r}: copied tensor mismatch")
                        got_bar = _unpack_int64(_load_rank_output(test_dir, r, "barrier", outs[bar_key]))
                        exp_bar = expected_d6_barrier(r, ranks)
                        if got_bar != exp_bar:
                            t_errors.append(
                                f"{tid} repeat {run_idx} rank {r}: barrier {got_bar} != {exp_bar}"
                            )
                else:
                    t_errors.append(f"unexpected test id {tid!r}")

        errors.extend(t_errors)
        tests_report[tid] = {"ok": not t_errors, "errors": t_errors, "launch_modes": observed_modes}

    ok = not errors
    return ok, {"batch_id": batch["batch_id"], "ok": ok, "errors": errors, "tests": tests_report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="Path to results/moe-coop-launch-003 directory")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    args = parser.parse_args(argv)
    ok, report = judge_bundle(args.bundle)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for tid, info in report["tests"].items():
            status = "OK" if info["ok"] else "FAILED"
            print(f"{tid}: {status}")
            for err in info["errors"]:
                print(f"  - {err}")
        for err in report["errors"]:
            if not any(err in info["errors"] for info in report["tests"].values()):
                print(f"bundle: {err}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
