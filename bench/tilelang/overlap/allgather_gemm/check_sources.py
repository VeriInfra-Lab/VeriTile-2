#!/usr/bin/env python3
"""Source-correspondence checker for TileScale allgather_gemm (K-S.2 / #291, #2333).

Checks:
1. Original `example_allgather_gemm_overlapped.py` matches the exact pinned SHA-1 and Git
   blob hash of `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` unchanged,
   repaired `example_allgather_gemm_overlapped_fixed.py` matches its pinned SHA-256,
   SHA-1, and Git blob content hashes (closing #2333), and both Python files carry valid
   `.attribution` sidecars.
2. `scripts/census/scan.py` recognizes the exact 3 kernels of the original (matching
   `bench/tilelang/overlap/SOURCES.md`) and the 4 kernels of the fixed variant.
3. AST checks verify both the original source patterns (`cuStreamWriteValue32`, single-row
   `owner_rank`, unguarded `group_size_m` in `main_persistent`, absent `ag_stream.wait_stream`)
   and the fixed variant repairs/hardening (`T.get_block`, `T.st(sys, release)`, `T.wait_eq(sys, acquire)`,
   straddling-tile `[owner_beg, owner_end]`, GEMM tile indices `B[k * block_K, pid_n * block_N]`
   and `C[pid_m * block_M, pid_n * block_N]`, `tile_id < total_tiles` before `group_size_m`,
   `ag_stream.wait_stream(current_stream)`, zero `cuStreamWriteValue32`).
4. Every anchor and theorem name in `REPORT.md` matches `Kernels.lean`, `Contract.lean`,
   and `Client.lean` (`Kernels.lean` is a hand-written transcription with zero `tilescale {`
   quotations per `#1606`, so the pinned content hash of the fixed source is the whole-file
   transcription pin), and the pure-Python reference matches the 2-rank fixture.
5. With `--self-test`, verifies that 10 targeted mutations (including GEMM tile index
   `pid_n` -> `pid_m`, wait value `1` -> `2`, and single-byte fixed-source edits) are rejected.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from scripts.census.scan import scan_source

PINNED_COMMIT = "71e71457d40ed6e6a2dad297936bfdbff21d104b"
ORIG_SHA1 = "b3c97fb19f8ab42fdd87c9777fcf5339edd214fd"
ORIG_GIT_BLOB = "dadb503cef265446165c0316b375610517786efe"
FIXED_SHA256 = "3eb9dfe0342ad77479b75c5f7b19eca7115aab233a7044fb91b4fff92f2a70f5"
FIXED_SHA1 = "30910ccbd3dab78e210bc05d4a66313f0868c293"
FIXED_GIT_BLOB = "6f75e93cc31a9f4984ad3315f4fb354d6a060b62"

EXPECTED_ANCHORS = [
    ("ts.ag.rank_query", "rankQuery_eq_dl"),
    ("ts.ag.pull_get_block", "pullGetBlock_lower"),
    ("ts.ag.pull_signal_release", "pullSignalRelease_lower"),
    ("ts.ag.gemm_wait_eq", "gemmWaitEq_lower"),
    ("ts.ag.orig_host_signal", "origHostSetSignal_lower"),
    ("ts.ag.spec_multimem_signal_add", "spec_multimemSignalAdd_lower"),
    ("ts.ag.spec_wait_ge", "spec_waitGe_lower"),
]

REQUIRED_CONTRACT_DEFS = [
    "agGemm_soundLaunch",
    "agGemm_noFault",
    "agGemm_drf",
    "agGemm_implementsAll",
    "agGemm_canCompleteFromEveryPrefix",
    "agGemm_completes",
    "agGemm_fixed_correct",
    "neg_origHostSignal_dataRace",
    "neg_relaxedSignal_dataRace",
    "neg_droppedWait_corrupts_output",
    "neg_nonSymmetric_fault",
]


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _find_top_func(tree: ast.AST, name: str) -> ast.FunctionDef:
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]  # type: ignore[attr-defined]
    assert len(matches) == 1, f"expected 1 top-level function {name}, found {len(matches)}"
    return matches[0]


def _find_nested_func(tree: ast.AST, outer_name: str, inner_name: str) -> ast.FunctionDef:
    outer = _find_top_func(tree, outer_name)
    inner = [n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == inner_name]
    assert len(inner) == 1, f"expected 1 inner function {outer_name}.{inner_name}, found {len(inner)}"
    return inner[0]


def _calls_by_name(node: ast.AST, target: str) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and ast.unparse(n.func) == target]


def _kw_str(call: ast.Call, name: str) -> str:
    for kw in call.keywords:
        if kw.arg == name:
            assert isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str), (
                f"keyword {name} in {ast.unparse(call)} must be a string literal"
            )
            return kw.value.value
    raise AssertionError(f"missing keyword {name!r} in {ast.unparse(call)}")


def check_attribution(py_name: str, expected_change_prefix: str) -> None:
    sidecar = HERE / f"{py_name}.attribution"
    assert sidecar.is_file(), f"missing attribution sidecar: {sidecar.name}"
    lines = sidecar.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 3, f"{sidecar.name}: expected at least 3 lines"
    assert lines[0] == (
        f"# Source: tile-ai/tilescale@{PINNED_COMMIT} "
        f"examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:1-351"
    ), f"{sidecar.name}: unexpected Source line: {lines[0]!r}"
    assert lines[1] == "# Licence: MIT", f"{sidecar.name}: unexpected Licence line: {lines[1]!r}"
    assert lines[2].startswith(f"# Changes: {expected_change_prefix}"), (
        f"{sidecar.name}: unexpected Changes line: {lines[2]!r}"
    )


def check_original_source(orig_bytes: bytes) -> None:
    """Verify original source is byte-identical to pinned TileScale 71e71457 and has expected defects."""
    actual_sha1 = hashlib.sha1(orig_bytes).hexdigest()
    actual_blob = _git_blob_sha1(orig_bytes)
    assert actual_sha1 == ORIG_SHA1, f"original SHA-1 mismatch: got {actual_sha1}, expected {ORIG_SHA1}"
    assert actual_blob == ORIG_GIT_BLOB, f"original git blob mismatch: got {actual_blob}, expected {ORIG_GIT_BLOB}"

    orig_text = orig_bytes.decode("utf-8")
    tree = ast.parse(orig_text, filename="example_allgather_gemm_overlapped.py")

    records = scan_source(orig_text, "bench/tilelang/overlap/allgather_gemm/example_allgather_gemm_overlapped.py")
    kernel_names = [r["function"] for r in records if r["kernel"]]
    assert kernel_names == [
        "reset_signal_kernel._reset_signal_kernel",
        "gemm_kernel.main",
        "gemm_kernel.main_persistent",
    ], f"unexpected original census kernels: {kernel_names}"

    # Original defect O1: host producer uses cuda.cuStreamWriteValue32.
    prod = _find_top_func(tree, "cp_engine_producer_all_gather_full_mesh_pull")
    assert len(_calls_by_name(prod, "cuda.cuStreamWriteValue32")) == 1, "original must call cuda.cuStreamWriteValue32"

    # Original defect O2: ag_gemm_op has no ag_stream.wait_stream call.
    op = _find_top_func(tree, "ag_gemm_op")
    assert len(_calls_by_name(op, "ag_stream.wait_stream")) == 0, "original ag_gemm_op must not wait on current_stream"

    # Original defect O3: gemm_kernel.main uses single-row owner_rank without owner_end.
    gemm_main = _find_nested_func(tree, "gemm_kernel", "main")
    waits = _calls_by_name(gemm_main, "T.wait_eq")
    assert len(waits) == 1 and len(waits[0].keywords) == 0, "original gemm_kernel.main calls default T.wait_eq"
    assert "owner_end" not in ast.unparse(gemm_main), "original gemm_kernel.main has no owner_end"

    # Original defect O4: main_persistent computes group_size_m before any bounds guard.
    gemm_pers = _find_nested_func(tree, "gemm_kernel", "main_persistent")
    serial_loops = [n for n in ast.walk(gemm_pers) if isinstance(n, ast.For)]
    outer_serial = [f for f in serial_loops if ast.unparse(f.iter) == "T.serial(waves)"]
    assert len(outer_serial) == 1
    first_if_idx = next(i for i, st in enumerate(outer_serial[0].body) if isinstance(st, ast.If))
    group_size_idx = next(
        i for i, st in enumerate(outer_serial[0].body)
        if isinstance(st, ast.Assign) and any(ast.unparse(t) == "group_size_m" for t in st.targets)
    )
    assert group_size_idx < first_if_idx, "original main_persistent computes group_size_m before bounds if"


def check_fixed_source_hash(fixed_bytes: bytes) -> None:
    """Verify repaired fixed source matches its pinned SHA-256, SHA-1, and Git blob hashes (#2333)."""
    actual_sha256 = hashlib.sha256(fixed_bytes).hexdigest()
    actual_sha1 = hashlib.sha1(fixed_bytes).hexdigest()
    actual_blob = _git_blob_sha1(fixed_bytes)
    assert actual_sha256 == FIXED_SHA256, (
        f"fixed source SHA-256 mismatch: got {actual_sha256}, expected {FIXED_SHA256}"
    )
    assert actual_sha1 == FIXED_SHA1, (
        f"fixed source SHA-1 mismatch: got {actual_sha1}, expected {FIXED_SHA1}"
    )
    assert actual_blob == FIXED_GIT_BLOB, (
        f"fixed source git blob mismatch: got {actual_blob}, expected {FIXED_GIT_BLOB}"
    )


def check_fixed_source_ast(fixed_text: str) -> None:
    """Verify repaired variant AST, census kernels, scopes/semantics, tile indices, and host stream repair."""
    tree = ast.parse(fixed_text, filename="example_allgather_gemm_overlapped_fixed.py")

    records = scan_source(fixed_text, "bench/tilelang/overlap/allgather_gemm/example_allgather_gemm_overlapped_fixed.py")
    kernel_names = [r["function"] for r in records if r["kernel"]]
    assert kernel_names == [
        "reset_signal_kernel._reset_signal_kernel",
        "allgather_pull_producer_kernel.main",
        "gemm_kernel.main",
        "gemm_kernel.main_persistent",
    ], f"unexpected fixed census kernels: {kernel_names}"

    # Zero cuStreamWriteValue32 calls remain in fixed variant.
    assert len(_calls_by_name(tree, "cuda.cuStreamWriteValue32")) == 0, (
        "fixed variant must not use cuda.cuStreamWriteValue32"
    )

    # 1. Repaired device pull producer kernel: T.get_rank, T.get_block(src_pe=src_rank), T.st(sys, release).
    prod = _find_nested_func(tree, "allgather_pull_producer_kernel", "main")
    assert len(_calls_by_name(prod, "T.get_rank")) == 1
    gets = _calls_by_name(prod, "T.get_block")
    assert len(gets) == 1, f"expected 1 T.get_block in producer, got {len(gets)}"
    get_kws = {kw.arg: ast.unparse(kw.value) for kw in gets[0].keywords}
    assert get_kws.get("src_pe") == "src_rank", f"T.get_block must set src_pe=src_rank: {get_kws}"
    assert get_kws.get("size") == "M_per_rank * K", f"T.get_block size must be M_per_rank * K: {get_kws}"
    assert get_kws.get("src", "").startswith("T.address_of(") and get_kws.get("dst", "").startswith("T.address_of(")

    sts = _calls_by_name(prod, "T.st")
    assert len(sts) == 1, f"expected 1 T.st in producer, got {len(sts)}"
    assert ast.unparse(sts[0].args[0]) == "signal_buffer[src_rank]"
    assert _kw_str(sts[0], "scope") == "sys", "producer signal store must use scope='sys'"
    assert _kw_str(sts[0], "sem") == "release", "producer signal store must use sem='release'"
    assert len(_calls_by_name(prod, "T.sync_threads")) >= 2, "producer must bracket T.st with T.sync_threads"

    # 2. Repaired GEMM kernels: straddling-tile [owner_beg, owner_end] + explicit T.wait_eq(sys, acquire).
    for fn_name in ("main", "main_persistent"):
        fn = _find_nested_func(tree, "gemm_kernel", fn_name)
        assert len(_calls_by_name(fn, "T.get_rank")) == 1
        waits = _calls_by_name(fn, "T.wait_eq")
        assert len(waits) == 1, f"expected 1 T.wait_eq in gemm_kernel.{fn_name}"
        assert ast.unparse(waits[0].args[0]) == "signal_buffer[owner_rank]"
        assert ast.unparse(waits[0].args[1]) == "1"
        assert _kw_str(waits[0], "scope") == "sys", f"gemm_kernel.{fn_name} wait must use scope='sys'"
        assert _kw_str(waits[0], "semantics") == "acquire", f"gemm_kernel.{fn_name} wait must use semantics='acquire'"
        assert len(_calls_by_name(fn, "T.sync_threads")) == 1
        src_fn = ast.unparse(fn)
        assert "owner_beg = row_beg // M_per_rank" in src_fn, f"missing owner_beg in gemm_kernel.{fn_name}"
        assert "owner_end = row_end // M_per_rank" in src_fn, f"missing owner_end in gemm_kernel.{fn_name}"
        serial_calls = [ast.unparse(c) for c in _calls_by_name(fn, "T.serial")]
        assert "T.serial(owner_beg, owner_end + 1)" in serial_calls, (
            f"missing straddling-tile wait loop in gemm_kernel.{fn_name}: {serial_calls}"
        )
        copy_calls = [ast.unparse(c) for c in _calls_by_name(fn, "T.copy")]
        assert "T.copy(B[k * block_K, pid_n * block_N], B_shared)" in copy_calls, (
            f"missing/mutated B tile copy index in gemm_kernel.{fn_name}: {copy_calls}"
        )
        assert "T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])" in copy_calls, (
            f"missing/mutated C tile copy index in gemm_kernel.{fn_name}: {copy_calls}"
        )

    # 3. Repaired main_persistent: `if tile_id < total_tiles:` precedes `group_size_m`.
    pers = _find_nested_func(tree, "gemm_kernel", "main_persistent")
    outer_serial = [
        n for n in ast.walk(pers)
        if isinstance(n, ast.For) and ast.unparse(n.iter) == "T.serial(waves)"
    ]
    assert len(outer_serial) == 1
    body = outer_serial[0].body
    assert len(body) == 2 and isinstance(body[1], ast.If), "main_persistent loop must guard body with if"
    assert ast.unparse(body[1].test) == "tile_id < total_tiles", (
        f"main_persistent guard must be `tile_id < total_tiles`, got `{ast.unparse(body[1].test)}`"
    )

    # 4. Repaired host `ag_gemm_op`: `ag_stream.wait_stream(current_stream)` precedes producer launch.
    op = _find_top_func(tree, "ag_gemm_op")
    wait_idx = None
    prod_with_idx = None
    for idx, stmt in enumerate(op.body):
        if isinstance(stmt, ast.Expr) and ast.unparse(stmt.value) == "ag_stream.wait_stream(current_stream)":
            wait_idx = idx
        if isinstance(stmt, ast.With) and any(
            ast.unparse(item.context_expr) == "torch.cuda.stream(ag_stream)" for item in stmt.items
        ):
            prod_with_idx = idx
    assert wait_idx is not None, "ag_gemm_op must call ag_stream.wait_stream(current_stream)"
    assert prod_with_idx is not None and wait_idx < prod_with_idx, (
        "ag_stream.wait_stream(current_stream) must precede producer launch on ag_stream"
    )


def check_fixed_source(fixed_bytes: bytes) -> None:
    """Verify repaired fixed source by exact content hash AND AST checks (#2333)."""
    check_fixed_source_hash(fixed_bytes)
    check_fixed_source_ast(fixed_bytes.decode("utf-8"))


def check_lean_and_report() -> None:
    """Verify anchors, theorem declarations, and concrete fixture arithmetic across Lean & REPORT.md."""
    kernels_text = (HERE / "Kernels.lean").read_text(encoding="utf-8")
    contract_text = (HERE / "Contract.lean").read_text(encoding="utf-8")
    client_text = (HERE / "Client.lean").read_text(encoding="utf-8")
    report_text = (HERE / "REPORT.md").read_text(encoding="utf-8")

    # Kernels.lean is a hand-written transcription (#1606 deferred, 0 tilescale { } quotations);
    # if a quotation is ever added, check_sources.py must be extended to AST-fingerprint it too.
    assert "tilescale {" not in kernels_text, (
        "Kernels.lean contains a tilescale { } quotation that must be AST-fingerprinted"
    )

    for anchor, thm in EXPECTED_ANCHORS:
        assert anchor in kernels_text, f"missing anchor {anchor} in Kernels.lean"
        assert re.search(rf"\btheorem\s+{re.escape(thm)}\b", kernels_text), f"missing theorem {thm} in Kernels.lean"
        assert anchor in report_text, f"missing anchor {anchor} in REPORT.md"
        assert thm in report_text, f"missing theorem {thm} in REPORT.md"

    for thm in REQUIRED_CONTRACT_DEFS:
        assert re.search(rf"\btheorem\s+{re.escape(thm)}\b", contract_text), f"missing theorem {thm} in Contract.lean"
        assert f"#axiomsClean {thm}" in client_text, f"missing #axiomsClean {thm} in Client.lean"
        assert thm in report_text, f"missing theorem {thm} in REPORT.md"

    # Cross-check concrete 2-rank allgather-GEMM fixture arithmetic in pure Python.
    A = [[1, 2], [3, 4]]
    B = [[5, 7], [2, 6]]
    expected = [[sum(A[row][k] * B[r][k] for k in range(2)) for row in range(2)] for r in range(2)]
    assert expected == [[19, 43], [14, 30]], f"unexpected fixture arithmetic: {expected}"
    assert 99 * 5 + 99 * 7 == 1188, "unexpected sentinel negative output"


def run_self_test(orig_bytes: bytes, fixed_bytes: bytes) -> None:
    """Verify 10 targeted mutations are rejected (both hash and AST checks where applicable)."""
    fixed_text = fixed_bytes.decode("utf-8")
    mutations: list[tuple[str, str, object]] = [
        (
            "modified original source byte",
            "orig",
            orig_bytes + b"\n",
        ),
        (
            "modified fixed source byte (content hash pin)",
            "fixed_hash",
            fixed_bytes + b"\n",
        ),
        (
            "mutate GEMM B tile index pid_n -> pid_m (#2333)",
            "fixed_both",
            fixed_text.replace(
                "T.copy(B[k * block_K, pid_n * block_N], B_shared)",
                "T.copy(B[k * block_K, pid_m * block_N], B_shared)",
                1,
            ),
        ),
        (
            "mutate T.wait_eq value 1 -> 2 (#2333)",
            "fixed_both",
            fixed_text.replace(
                'T.wait_eq(signal_buffer[owner_rank], 1, scope="sys", semantics="acquire")',
                'T.wait_eq(signal_buffer[owner_rank], 2, scope="sys", semantics="acquire")',
                1,
            ),
        ),
        (
            "downgrade producer T.st scope='sys' -> 'gpu'",
            "fixed_both",
            fixed_text.replace('scope="sys", sem="release"', 'scope="gpu", sem="release"', 1),
        ),
        (
            "downgrade producer T.st sem='release' -> 'weak'",
            "fixed_both",
            fixed_text.replace('scope="sys", sem="release"', 'scope="sys", sem="weak"', 1),
        ),
        (
            "downgrade consumer T.wait_eq semantics='acquire' -> 'volatile'",
            "fixed_both",
            fixed_text.replace('scope="sys", semantics="acquire"', 'scope="sys", semantics="volatile"', 1),
        ),
        (
            "drop ag_stream.wait_stream(current_stream) pre-join",
            "fixed_both",
            fixed_text.replace("    ag_stream.wait_stream(current_stream)\n", "", 1),
        ),
        (
            "drop straddling-tile owner_end loop in gemm_kernel.main",
            "fixed_both",
            fixed_text.replace("T.serial(owner_beg, owner_end + 1)", "T.serial(owner_beg, owner_beg + 1)", 1),
        ),
        (
            "remove main_persistent tile_id < total_tiles guard",
            "fixed_both",
            fixed_text.replace("if tile_id < total_tiles:", "if tile_id >= 0:", 1),
        ),
    ]
    for label, target, mutated in mutations:
        if target == "orig":
            assert mutated != orig_bytes, f"mutation {label!r} did not alter original"
            failed = False
            try:
                check_original_source(mutated)  # type: ignore[arg-type]
            except AssertionError:
                failed = True
            assert failed, f"self-test mutation was NOT rejected: {label}"
        elif target == "fixed_hash":
            assert mutated != fixed_bytes, f"mutation {label!r} did not alter fixed source"
            failed = False
            try:
                check_fixed_source(mutated)  # type: ignore[arg-type]
            except AssertionError:
                failed = True
            assert failed, f"self-test hash mutation was NOT rejected: {label}"
        else:
            assert mutated != fixed_text, f"mutation {label!r} did not alter fixed source"
            mutated_str: str = mutated  # type: ignore[assignment]
            for check_name, fn, arg in (
                ("content hash", check_fixed_source_hash, mutated_str.encode("utf-8")),
                ("AST", check_fixed_source_ast, mutated_str),
            ):
                failed = False
                try:
                    fn(arg)
                except AssertionError:
                    failed = True
                assert failed, f"self-test {check_name} check did NOT reject: {label}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run negative mutation self-tests")
    args = parser.parse_args()

    orig_bytes = (HERE / "example_allgather_gemm_overlapped.py").read_bytes()
    fixed_bytes = (HERE / "example_allgather_gemm_overlapped_fixed.py").read_bytes()

    check_attribution("example_allgather_gemm_overlapped.py", "unmodified copy")
    check_attribution("example_allgather_gemm_overlapped_fixed.py", "patched against the pinned source")
    check_original_source(orig_bytes)
    check_fixed_source(fixed_bytes)
    check_lean_and_report()
    if args.self_test:
        run_self_test(orig_bytes, fixed_bytes)
        print("check_sources.py: OK (original & fixed SHA/blob pins, fixed AST, anchors, fixture, 10/10 mutation self-tests passed)")
    else:
        print("check_sources.py: OK (original & fixed SHA/blob pins, fixed AST, anchors, fixture passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
