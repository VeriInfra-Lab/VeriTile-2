#!/usr/bin/env python3
"""Verify TileScale Tutorial 05 (K10 and K11) source digests, AST correspondence, conventions, and references."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
K10_PY = HERE / "k10_ring_reduce.py"
K11_PY = HERE / "k11_atomic_cas_barrier.py"
K10_LEAN = HERE / "References" / "K10RingReduce.lean"
K11_LEAN = HERE / "References" / "K11AtomicCasBarrier.lean"
LEAN_UMBRELLA = HERE / "References.lean"

EXPECTED_SHA256 = {
    "k10_ring_reduce.py": "5f269ec8979d53fac270a7d92b9cd401b0ed3eabc81e5ac8da443ddd196391e0",
    "k11_atomic_cas_barrier.py": "7313e2f44c1953cd9877f727a51a658911c4d6b45d1487dfa93ae2a56669531b",
}

sys.path.insert(0, str(HERE.parent / "T01"))
import check_sources as t01_reader  # noqa: E402


def check_k10_conventions(py_fn: ast.FunctionDef) -> None:
    fn_code = ast.unparse(py_fn)
    for forbidden in ("nvshmem", "libshmem", "barrier_blocks", "sync_blocks", "sizeof", "T.st", "T.wait_", "T.put_"):
        if forbidden in fn_code:
            raise ValueError(f"K10: forbidden token {forbidden!r} in local TileScale ring-reduce kernel")

    serial_loops = [
        node for node in ast.walk(py_fn)
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and t01_reader._call_name(node.iter) == "T.serial"
    ]
    if len(serial_loops) != 2:
        raise ValueError(f"K10: expected 2 T.serial loops (elem and ring i), found {len(serial_loops)}")


def check_k11_conventions(py_fn: ast.FunctionDef) -> None:
    fn_code = ast.unparse(py_fn)
    for forbidden in ("nvshmem", "libshmem", "barrier_blocks", "sync_blocks", "sizeof", "atomic_cas"):
        if forbidden in fn_code:
            raise ValueError(f"K11: forbidden token {forbidden!r} in TileScale barrier kernel")

    st_calls: list[ast.Call] = []
    wait_calls: list[ast.Call] = []
    sync_calls: list[ast.Call] = []
    for node in ast.walk(py_fn):
        if isinstance(node, ast.Call):
            cname = t01_reader._call_name(node)
            if cname == "T.st":
                st_calls.append(node)
            elif cname == "T.wait_eq":
                wait_calls.append(node)
            elif cname == "T.sync_threads":
                sync_calls.append(node)

    if (len(st_calls), len(wait_calls), len(sync_calls)) != (2, 2, 1):
        raise ValueError(
            f"K11: unexpected call counts (st, wait_eq, sync_threads) = "
            f"{(len(st_calls), len(wait_calls), len(sync_calls))}, expected (2, 2, 1)"
        )

    for call in st_calls:
        if not call.args or t01_reader._is_address_of(call.args[0]):
            raise ValueError("K11: T.st must take indexed buffer element directly, not T.address_of")
        kw = t01_reader._kwarg_map(call)
        if ast.unparse(kw.get("scope", ast.Constant(None))) != "'sys'":
            raise ValueError("K11: T.st must use scope='sys'")
        if ast.unparse(kw.get("sem", ast.Constant(None))) != "'release'":
            raise ValueError("K11: T.st must use sem='release'")
        if "dst_pe" not in kw:
            raise ValueError("K11: T.st must pass dst_pe explicitly")

    for call in wait_calls:
        if not call.args or t01_reader._is_address_of(call.args[0]):
            raise ValueError("K11: T.wait_eq must take indexed buffer element directly, not T.address_of")
        kw = t01_reader._kwarg_map(call)
        if ast.unparse(kw.get("scope", ast.Constant(None))) != "'sys'":
            raise ValueError("K11: T.wait_eq must use scope='sys'")
        if ast.unparse(kw.get("semantics", ast.Constant(None))) != "'acquire'":
            raise ValueError("K11: T.wait_eq must use semantics='acquire'")


def check_lean_anchors(lean_text: str, module_name: str, umbrella_text: str, has_sync: bool) -> None:
    if f"import bench.tilelang.tutorials.T05.References.{module_name}" not in umbrella_text:
        raise ValueError(f"References.lean must import {module_name}")
    tokens = [
        "theorem program_accepted : program.accepted = Bool.true",
        "theorem program_noncoherent_ok",
        "theorem program_calls_shape",
        "#axiomsClean program_accepted",
        "#axiomsClean program_noncoherent_ok",
        "#axiomsClean program_calls_shape",
    ]
    if has_sync:
        tokens.extend([
            "theorem parsed_sync_calls_lower",
            "#axiomsClean parsed_sync_calls_lower",
            "Mem.lower .tileScale71e7145 .st",
            "Comm.lowerWait .eq",
        ])
    for token in tokens:
        if token not in lean_text:
            raise ValueError(f"{module_name}.lean missing anchor {token!r}")
    for forbidden in ("open private", "sorry", "def launch", "Launch PC"):
        if forbidden in lean_text:
            raise ValueError(f"{module_name}.lean contains forbidden token {forbidden!r}")


def check_one(
    py_name: str,
    fn_name: str,
    module_name: str,
    py_bytes: bytes,
    lean_text: str,
    umbrella_text: str,
    *,
    is_k11: bool,
    check_hash: bool = True,
) -> None:
    if check_hash and hashlib.sha256(py_bytes).hexdigest() != EXPECTED_SHA256[py_name]:
        raise ValueError(f"{py_name}: SHA-256 digest mismatch")
    py_text = py_bytes.decode("utf-8")
    py_mod = ast.parse(py_text)
    py_fn = t01_reader.extract_function(py_mod, fn_name)
    if is_k11:
        check_k11_conventions(py_fn)
    else:
        check_k10_conventions(py_fn)

    block = t01_reader.extract_tilescale_block(lean_text, "program")
    converted = t01_reader.tilescale_suite_to_python(block)
    lean_mod = ast.parse(converted)
    lean_fn = t01_reader.extract_function(lean_mod, fn_name)
    if ast.dump(py_fn) != ast.dump(lean_fn):
        raise ValueError(
            f"AST mismatch between {py_name} and {module_name}.lean:\n"
            f"--- Python ---\n{ast.unparse(py_fn)}\n"
            f"--- Lean ---\n{ast.unparse(lean_fn)}"
        )
    check_lean_anchors(lean_text, module_name, umbrella_text, has_sync=is_k11)


def check_references() -> None:
    spec10 = importlib.util.spec_from_file_location("ts_t05_k10", K10_PY)
    assert spec10 is not None and spec10.loader is not None
    mod10 = importlib.util.module_from_spec(spec10)
    spec10.loader.exec_module(mod10)

    spec11 = importlib.util.spec_from_file_location("ts_t05_k11", K11_PY)
    assert spec11 is not None and spec11.loader is not None
    mod11 = importlib.util.module_from_spec(spec11)
    spec11.loader.exec_module(mod11)

    # K10 3-rank, 2x2 per-rank reduce-scatter reference check (exact int + bf16).
    inputs = [
        [[100 * r + 10 * row + col + 1 for col in range(2)] for row in range(6)]
        for r in range(3)
    ]
    out_int = mod10.reference_reduce_scatter(inputs, bf16=False)
    for dst in range(3):
        for row in range(2):
            for col in range(2):
                expected = sum(inputs[src][dst * 2 + row][col] for src in range(3))
                if out_int[dst][row][col] != expected:
                    raise ValueError(f"K10 int mismatch at dst={dst} ({row},{col}): {out_int[dst][row][col]} != {expected}")
    out_bf16 = mod10.reference_reduce_scatter(inputs, bf16=True)
    if len(out_bf16) != 3 or len(out_bf16[0]) != 2:
        raise ValueError("K10 bf16 shape mismatch")

    # K11 3-rank single-round and 4-round reuse reference check.
    res1 = mod11.reference_barrier_all_intra_node(3, rounds=1)
    if res1["flags"] != [[0, 0, 0]] * 3:
        raise ValueError(f"K11 1-round flags mismatch: {res1['flags']}")
    res4 = mod11.reference_barrier_all_intra_node(3, rounds=4)
    if res4["flags"] != [[0, 0, 0]] * 3:
        raise ValueError(f"K11 4-round flags mismatch: {res4['flags']}")
    res_neg = mod11.reference_barrier_all_intra_node(2, rounds=1, reset_value=2)
    if res_neg["flags"] != [[2, 2], [2, 2]]:
        raise ValueError(f"K11 nonzero-reset flags mismatch: {res_neg['flags']}")


def self_test(k10_bytes: bytes, k11_bytes: bytes, k10_lean: str, k11_lean: str, umb: str) -> None:
    mutate = t01_reader._mutate_once
    k10_text = k10_bytes.decode("utf-8")
    k11_text = k11_bytes.decode("utf-8")

    cases = [
        ("K10 sha256 mismatch", lambda: check_one("k10_ring_reduce.py", "kernel_ring_reduce", "K10RingReduce", (k10_text + "\n# x\n").encode("utf-8"), k10_lean, umb, is_k11=False, check_hash=True)),
        ("K11 sha256 mismatch", lambda: check_one("k11_atomic_cas_barrier.py", "barrier_all_intra_node_kernel", "K11AtomicCasBarrier", (k11_text + "\n# x\n").encode("utf-8"), k11_lean, umb, is_k11=True, check_hash=True)),
        ("K10 AST ring index mismatch", lambda: check_one("k10_ring_reduce.py", "kernel_ring_reduce", "K10RingReduce", k10_bytes, mutate(k10_lean, "(i + begin_idx + 1)", "(i + begin_idx)"), umb, is_k11=False, check_hash=True)),
        ("K11 AST peer mismatch", lambda: check_one("k11_atomic_cas_barrier.py", "barrier_all_intra_node_kernel", "K11AtomicCasBarrier", k11_bytes, mutate(k11_lean, "dst_pe=tx", "dst_pe=rank"), umb, is_k11=True, check_hash=True)),
        ("K11 weakened scope sys->gpu", lambda: check_one("k11_atomic_cas_barrier.py", "barrier_all_intra_node_kernel", "K11AtomicCasBarrier", mutate(k11_text, 'scope="sys"', 'scope="gpu"').encode("utf-8"), mutate(k11_lean, 'scope="sys"', 'scope="gpu"'), umb, is_k11=True, check_hash=False)),
        ("K11 weakened semantics acquire->volatile", lambda: check_one("k11_atomic_cas_barrier.py", "barrier_all_intra_node_kernel", "K11AtomicCasBarrier", mutate(k11_text, 'semantics="acquire"', 'semantics="volatile"').encode("utf-8"), mutate(k11_lean, 'semantics="acquire"', 'semantics="volatile"'), umb, is_k11=True, check_hash=False)),
        ("K11 outer T.address_of on T.st", lambda: check_one("k11_atomic_cas_barrier.py", "barrier_all_intra_node_kernel", "K11AtomicCasBarrier", mutate(k11_text, "symm_flag[rank],\n                    SIGNAL_VALUE,", "T.address_of(symm_flag[rank]),\n                    SIGNAL_VALUE,").encode("utf-8"), mutate(k11_lean, "symm_flag[rank],\n            SIGNAL_VALUE,", "T.address_of(symm_flag[rank]),\n            SIGNAL_VALUE,"), umb, is_k11=True, check_hash=False)),
        ("K10 missing umbrella import", lambda: check_one("k10_ring_reduce.py", "kernel_ring_reduce", "K10RingReduce", k10_bytes, k10_lean, "", is_k11=False, check_hash=True)),
    ]
    for label, thunk in cases:
        try:
            thunk()
        except ValueError:
            continue
        raise SystemExit(f"self-test [{label}] unexpectedly passed")
    print(f"T05 self-test passed: all {len(cases)} negative mutations rejected.")


def main() -> int:
    k10_bytes = K10_PY.read_bytes()
    k11_bytes = K11_PY.read_bytes()
    k10_lean = K10_LEAN.read_text(encoding="utf-8")
    k11_lean = K11_LEAN.read_text(encoding="utf-8")
    umb = LEAN_UMBRELLA.read_text(encoding="utf-8")

    check_one("k10_ring_reduce.py", "kernel_ring_reduce", "K10RingReduce", k10_bytes, k10_lean, umb, is_k11=False, check_hash=True)
    check_one("k11_atomic_cas_barrier.py", "barrier_all_intra_node_kernel", "K11AtomicCasBarrier", k11_bytes, k11_lean, umb, is_k11=True, check_hash=True)
    check_references()
    print("TileScale T05 (K10 & K11) source check passed: SHA-256, verbatim ASTs, 71e71457 conventions, Lean anchors, and 3-rank references.")
    if "--self-test" in sys.argv:
        self_test(k10_bytes, k11_bytes, k10_lean, k11_lean, umb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
