#!/usr/bin/env python3
"""Verify TileScale Tutorial 03 (K3 and K4) source digests, AST correspondence, conventions, and references."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
K3_PY = HERE / "all_gather_push_1d.py"
K4_PY = HERE / "all_gather_push_2d.py"
K3_LEAN = HERE / "References" / "K3AllGatherPush1D.lean"
K4_LEAN = HERE / "References" / "K4AllGatherPush2D.lean"
LEAN_UMBRELLA = HERE / "References.lean"

EXPECTED_SHA256 = {
    "all_gather_push_1d.py": "90da2c1d04c9a9dd67accadc5f06af32046b56c3a002c846190ff6d409703d59",
    "all_gather_push_2d.py": "e10e91a8456d0d73b44da8f0402bdb1065e015ae21417b924b609afd1a57f2f3",
}

sys.path.insert(0, str(HERE.parent / "T01"))
import check_sources as t01_reader  # noqa: E402


def check_conventions(
    py_fn: ast.FunctionDef,
    _py_text: str,
    expected_counts: tuple[int, int, int],
    label: str,
) -> None:
    fn_code = ast.unparse(py_fn)
    for forbidden in ("nvshmem", "libshmem", "barrier_blocks", "sync_blocks", "sizeof"):
        if forbidden in fn_code:
            raise ValueError(f"{label}: forbidden token {forbidden!r} in TileScale kernel")

    st_calls: list[ast.Call] = []
    wait_calls: list[ast.Call] = []
    put_calls: list[ast.Call] = []
    for node in ast.walk(py_fn):
        if isinstance(node, ast.Call):
            cname = t01_reader._call_name(node)
            if cname == "T.st":
                st_calls.append(node)
            elif cname == "T.wait_eq":
                wait_calls.append(node)
            elif cname == "T.put_block":
                put_calls.append(node)

    got_counts = (len(st_calls), len(wait_calls), len(put_calls))
    if got_counts != expected_counts:
        raise ValueError(f"{label}: unexpected call counts (st, wait_eq, put_block) = {got_counts}, expected {expected_counts}")

    for call in st_calls:
        if not call.args or t01_reader._is_address_of(call.args[0]):
            raise ValueError(f"{label}: T.st must take indexed buffer element directly, not T.address_of")
        kw = t01_reader._kwarg_map(call)
        if ast.unparse(kw.get("scope", ast.Constant(None))) != "'sys'":
            raise ValueError(f"{label}: T.st must use scope='sys'")
        if ast.unparse(kw.get("sem", ast.Constant(None))) != "'release'":
            raise ValueError(f"{label}: T.st must use sem='release'")
        if "dst_pe" not in kw:
            raise ValueError(f"{label}: T.st must pass dst_pe explicitly")

    for call in wait_calls:
        if not call.args or t01_reader._is_address_of(call.args[0]):
            raise ValueError(f"{label}: T.wait_eq must take indexed buffer element directly, not T.address_of")
        kw = t01_reader._kwarg_map(call)
        if ast.unparse(kw.get("scope", ast.Constant(None))) != "'sys'":
            raise ValueError(f"{label}: T.wait_eq must use scope='sys'")
        if ast.unparse(kw.get("semantics", ast.Constant(None))) != "'acquire'":
            raise ValueError(f"{label}: T.wait_eq must use semantics='acquire'")

    for call in put_calls:
        if len(call.args) < 3 or not (t01_reader._is_address_of(call.args[0]) and t01_reader._is_address_of(call.args[1])):
            raise ValueError(f"{label}: T.put_block must wrap src and dst in T.address_of(...)")
        if ast.unparse(call.args[2]) != "ELEMS_PER_RANK":
            raise ValueError(f"{label}: T.put_block size must be ELEMS_PER_RANK, got {ast.unparse(call.args[2])!r}")
        if "dst_pe" not in t01_reader._kwarg_map(call):
            raise ValueError(f"{label}: T.put_block must pass dst_pe explicitly")


def check_lean_anchors(lean_text: str, module_name: str, umbrella_text: str) -> None:
    if f"import bench.tilelang.tutorials.T03.References.{module_name}" not in umbrella_text:
        raise ValueError(f"References.lean must import {module_name}")
    for token in (
        "theorem program_accepted : program.accepted = Bool.true",
        "theorem program_noncoherent_ok",
        "theorem program_calls_shape",
        "theorem parsed_sync_calls_lower",
        "#axiomsClean program_accepted",
        "#axiomsClean program_noncoherent_ok",
        "#axiomsClean program_calls_shape",
        "#axiomsClean parsed_sync_calls_lower",
        "Mem.lower .tileScale71e7145 .st",
        "Comm.lowerWait .eq",
    ):
        if token not in lean_text:
            raise ValueError(f"{module_name}.lean missing anchor {token!r}")
    for forbidden in ("open private", "sorry", "def launch", "Launch PC"):
        if forbidden in lean_text:
            raise ValueError(f"{module_name}.lean contains forbidden token {forbidden!r}")


def check_one(
    py_name: str,
    fn_name: str,
    module_name: str,
    expected_counts: tuple[int, int, int],
    py_bytes: bytes,
    lean_text: str,
    umbrella_text: str,
    check_hash: bool = True,
) -> None:
    if check_hash and hashlib.sha256(py_bytes).hexdigest() != EXPECTED_SHA256[py_name]:
        raise ValueError(f"{py_name}: SHA-256 digest mismatch")
    py_text = py_bytes.decode("utf-8")
    py_mod = ast.parse(py_text)
    py_fn = t01_reader.extract_function(py_mod, fn_name)
    check_conventions(py_fn, py_text, expected_counts, module_name)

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
    check_lean_anchors(lean_text, module_name, umbrella_text)


def check_references() -> None:
    spec3 = importlib.util.spec_from_file_location("ts_t03_k3", K3_PY)
    assert spec3 is not None and spec3.loader is not None
    mod3 = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(mod3)

    spec4 = importlib.util.spec_from_file_location("ts_t03_k4", K4_PY)
    assert spec4 is not None and spec4.loader is not None
    mod4 = importlib.util.module_from_spec(spec4)
    spec4.loader.exec_module(mod4)

    segments = [[10 * r + 1, 10 * r + 2] for r in range(4)]
    res3 = mod3.reference_all_gather_push_1d(segments, signal_value=11)
    for r in range(4):
        if res3["buffers"][r] != segments:
            raise ValueError(f"K3 rank {r} buffer mismatch")
        expected_flags = [0 if i == r else 11 for i in range(4)]
        if res3["flags"][r] != expected_flags:
            raise ValueError(f"K3 rank {r} flags mismatch: {res3['flags'][r]}")

    for nnodes in (1, 2):
        res4 = mod4.reference_all_gather_push_2d(segments, nnodes=nnodes, signal_value=11)
        for r in range(4):
            if res4["buffers"][r] != segments:
                raise ValueError(f"K4 (nnodes={nnodes}) rank {r} buffer mismatch")
            expected_flags = [0 if i == r else 11 for i in range(4)]
            if res4["flags"][r] != expected_flags:
                raise ValueError(f"K4 (nnodes={nnodes}) rank {r} flags mismatch: {res4['flags'][r]}")


def self_test(k3_bytes: bytes, k4_bytes: bytes, k3_lean: str, k4_lean: str, umb: str) -> None:
    mutate = t01_reader._mutate_once
    k3_text = k3_bytes.decode("utf-8")
    k4_text = k4_bytes.decode("utf-8")

    cases = [
        ("K3 sha256 mismatch", lambda: check_one("all_gather_push_1d.py", "all_gather_push_1d_kernel", "K3AllGatherPush1D", (1, 1, 1), (k3_text + "\n# x\n").encode("utf-8"), k3_lean, umb, True)),
        ("K4 sha256 mismatch", lambda: check_one("all_gather_push_2d.py", "all_gather_push_2d_kernel", "K4AllGatherPush2D", (2, 2, 2), (k4_text + "\n# x\n").encode("utf-8"), k4_lean, umb, True)),
        ("K3 AST operand mismatch", lambda: check_one("all_gather_push_1d.py", "all_gather_push_1d_kernel", "K3AllGatherPush1D", (1, 1, 1), k3_bytes, mutate(k3_lean, "dst_pe=pid", "dst_pe=rank"), umb, True)),
        ("K4 AST operand mismatch", lambda: check_one("all_gather_push_2d.py", "all_gather_push_2d_kernel", "K4AllGatherPush2D", (2, 2, 2), k4_bytes, mutate(k4_lean, "dst_pe=peer", "dst_pe=pid"), umb, True)),
        ("K3 weakened scope sys->gpu", lambda: check_one("all_gather_push_1d.py", "all_gather_push_1d_kernel", "K3AllGatherPush1D", (1, 1, 1), mutate(k3_text, 'scope="sys"', 'scope="gpu"').encode("utf-8"), mutate(k3_lean, 'scope="sys"', 'scope="gpu"'), umb, False)),
        ("K4 weakened semantics acquire->volatile", lambda: check_one("all_gather_push_2d.py", "all_gather_push_2d_kernel", "K4AllGatherPush2D", (2, 2, 2), mutate(k4_text, 'semantics="acquire"', 'semantics="volatile"').encode("utf-8"), mutate(k4_lean, 'semantics="acquire"', 'semantics="volatile"'), umb, False)),
        ("K4 outer T.address_of on T.st", lambda: check_one("all_gather_push_2d.py", "all_gather_push_2d_kernel", "K4AllGatherPush2D", (2, 2, 2), mutate(k4_text, "symm_flag[rank],", "T.address_of(symm_flag[rank]),").encode("utf-8"), mutate(k4_lean, "symm_flag[rank],", "T.address_of(symm_flag[rank]),"), umb, False)),
        ("K3 missing umbrella import", lambda: check_one("all_gather_push_1d.py", "all_gather_push_1d_kernel", "K3AllGatherPush1D", (1, 1, 1), k3_bytes, k3_lean, "", True)),
    ]
    for label, thunk in cases:
        try:
            thunk()
        except ValueError:
            continue
        raise SystemExit(f"self-test [{label}] unexpectedly passed")
    print(f"T03 self-test passed: all {len(cases)} negative mutations rejected.")


def main() -> int:
    k3_bytes = K3_PY.read_bytes()
    k4_bytes = K4_PY.read_bytes()
    k3_lean = K3_LEAN.read_text(encoding="utf-8")
    k4_lean = K4_LEAN.read_text(encoding="utf-8")
    umb = LEAN_UMBRELLA.read_text(encoding="utf-8")

    check_one("all_gather_push_1d.py", "all_gather_push_1d_kernel", "K3AllGatherPush1D", (1, 1, 1), k3_bytes, k3_lean, umb, True)
    check_one("all_gather_push_2d.py", "all_gather_push_2d_kernel", "K4AllGatherPush2D", (2, 2, 2), k4_bytes, k4_lean, umb, True)
    check_references()
    print("TileScale T03 (K3 & K4) source check passed: SHA-256, verbatim ASTs, 71e71457 conventions, Lean anchors, and 4-rank (1x4 & 2x2) references.")
    if "--self-test" in sys.argv:
        self_test(k3_bytes, k4_bytes, k3_lean, k4_lean, umb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
