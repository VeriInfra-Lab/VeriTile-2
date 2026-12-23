#!/usr/bin/env python3
"""Verify TileScale Tutorial 04 (K6) source digest, AST correspondence, conventions, and reference."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_SOURCE = HERE / "deepseek_infer_all2all.py"
LEAN_REF = HERE / "References" / "K6AllToAll.lean"
LEAN_UMBRELLA = HERE / "References.lean"

EXPECTED_SHA256 = "b3ef91de5c36298d6c1493eb1a3c11a602b2d1b3d60158aabae1ff450b47d295"

sys.path.insert(0, str(HERE.parent / "T01"))
import check_sources as t01_reader  # noqa: E402


def check_conventions(py_fn: ast.FunctionDef, _py_text: str) -> None:
    fn_code = ast.unparse(py_fn)
    for forbidden in ("nvshmem", "libshmem", "barrier_blocks", "sync_blocks", "sizeof"):
        if forbidden in fn_code:
            raise ValueError(f"forbidden token {forbidden!r} in TileScale kernel")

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

    if len(st_calls) != 1 or len(wait_calls) != 1 or len(put_calls) != 5:
        raise ValueError(
            f"unexpected call counts: st={len(st_calls)}, wait_eq={len(wait_calls)}, put_block={len(put_calls)}"
        )

    st = st_calls[0]
    if not st.args or t01_reader._is_address_of(st.args[0]):
        raise ValueError("T.st must take indexed buffer element directly, not T.address_of")
    kw = t01_reader._kwarg_map(st)
    if ast.unparse(kw.get("scope", ast.Constant(None))) != "'sys'":
        raise ValueError("K6 T.st must use scope='sys'")
    if ast.unparse(kw.get("sem", ast.Constant(None))) != "'release'":
        raise ValueError("K6 T.st must use sem='release'")
    if ast.unparse(kw.get("dst_pe", ast.Constant(None))) != "pid":
        raise ValueError("K6 T.st must pass dst_pe=pid")

    wait = wait_calls[0]
    if not wait.args or t01_reader._is_address_of(wait.args[0]):
        raise ValueError("T.wait_eq must take indexed buffer element directly, not T.address_of")
    wkw = t01_reader._kwarg_map(wait)
    if ast.unparse(wkw.get("scope", ast.Constant(None))) != "'sys'":
        raise ValueError("K6 T.wait_eq must use scope='sys'")
    if ast.unparse(wkw.get("semantics", ast.Constant(None))) != "'acquire'":
        raise ValueError("K6 T.wait_eq must use semantics='acquire'")

    allowed_sizes = {"HIDDEN", "EXPERTS_PER_RANK + 1"}
    for call in put_calls:
        if len(call.args) < 3 or not (t01_reader._is_address_of(call.args[0]) and t01_reader._is_address_of(call.args[1])):
            raise ValueError("T.put_block must wrap src and dst in T.address_of(...)")
        sz = ast.unparse(call.args[2])
        if sz not in allowed_sizes:
            raise ValueError(f"K6 T.put_block size must be compile-time constant in {allowed_sizes}, got {sz!r}")
        if "dst_pe" not in t01_reader._kwarg_map(call):
            raise ValueError("K6 T.put_block must pass dst_pe explicitly")


def check_lean_anchors(lean_text: str, umbrella_text: str) -> None:
    if "import bench.tilelang.tutorials.T04.References.K6AllToAll" not in umbrella_text:
        raise ValueError("References.lean must import K6AllToAll")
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
            raise ValueError(f"K6AllToAll.lean missing anchor {token!r}")
    for forbidden in ("open private", "sorry", "def launch", "Launch PC"):
        if forbidden in lean_text:
            raise ValueError(f"K6AllToAll.lean contains forbidden token {forbidden!r}")


def check_correspondence(py_bytes: bytes, lean_text: str, umbrella_text: str, check_hash: bool = True) -> None:
    if check_hash and hashlib.sha256(py_bytes).hexdigest() != EXPECTED_SHA256:
        raise ValueError(f"{PY_SOURCE.name}: SHA-256 digest mismatch")
    py_text = py_bytes.decode("utf-8")
    py_mod = ast.parse(py_text)
    py_fn = t01_reader.extract_function(py_mod, "all_to_all_kernel")
    check_conventions(py_fn, py_text)

    block = t01_reader.extract_tilescale_block(lean_text, "program")
    converted = t01_reader.tilescale_suite_to_python(block)
    lean_mod = ast.parse(converted)
    lean_fn = t01_reader.extract_function(lean_mod, "all_to_all_kernel")
    if ast.dump(py_fn) != ast.dump(lean_fn):
        raise ValueError(
            "AST mismatch between deepseek_infer_all2all.py and K6AllToAll.lean:\n"
            f"--- Python ---\n{ast.unparse(py_fn)}\n"
            f"--- Lean ---\n{ast.unparse(lean_fn)}"
        )
    check_lean_anchors(lean_text, umbrella_text)


def check_reference() -> None:
    spec = importlib.util.spec_from_file_location("ts_t04_k6", PY_SOURCE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 3-rank, 6-expert (2 experts/rank), asymmetric routing round-trip test across both double-buffer banks.
    scattered = [
        [[11, 12], [13, 14], [15, 16], [17, 18]],
        [[21, 22], [23, 24], [25, 26]],
        [[31, 32], [33, 34], [35, 36], [37, 38], [39, 40]],
    ]
    splits = [
        [1, 0, 1, 1, 0, 1],  # rank 0: 1 to r0, 2 to r1, 1 to r2
        [0, 2, 0, 0, 1, 0],  # rank 1: 2 to r0, 0 to r1, 1 to r2
        [1, 1, 2, 0, 0, 1],  # rank 2: 2 to r0, 2 to r1, 1 to r2
    ]
    for act_pos in (0, 1):
        res = mod.reference_dispatch_combine(scattered, splits, max_m=5, hidden=2, act_pos=act_pos)
        if res["combined"] != scattered:
            raise ValueError(f"K6 dispatch-combine round-trip mismatch at act_pos={act_pos}: {res['combined']}")
        # Rank 0 receives 1 (from r0) + 2 (from r1) + 2 (from r2) = 5 tokens.
        if len(res["dispatched"][0]) != 5 or len(res["dispatched"][1]) != 4 or len(res["dispatched"][2]) != 3:
            raise ValueError(f"unexpected dispatched counts: {[len(x) for x in res['dispatched']]}")


def self_test(py_bytes: bytes, lean_text: str, umbrella_text: str) -> None:
    mutate = t01_reader._mutate_once
    py_text = py_bytes.decode("utf-8")
    cases = [
        ("sha256 pin mismatch", (py_text + "\n# changed\n").encode("utf-8"), lean_text, umbrella_text, True),
        ("AST operand mismatch in Lean", py_bytes, mutate(lean_text, "dst_pe=pid", "dst_pe=rank"), umbrella_text, True),
        (
            "weakened T.st scope sys->gpu",
            mutate(py_text, 'scope="sys"', 'scope="gpu"').encode("utf-8"),
            mutate(lean_text, 'scope="sys"', 'scope="gpu"'),
            umbrella_text,
            False,
        ),
        (
            "weakened T.wait_eq semantics acquire->volatile",
            mutate(py_text, 'semantics="acquire"', 'semantics="volatile"').encode("utf-8"),
            mutate(lean_text, 'semantics="acquire"', 'semantics="volatile"'),
            umbrella_text,
            False,
        ),
        (
            "runtime T.put_block size num_rows_cur_block * HIDDEN",
            mutate(py_text, "HIDDEN,\n                        dst_pe=pid,", "num_rows_cur_block * HIDDEN,\n                        dst_pe=pid,").encode("utf-8"),
            mutate(lean_text, "HIDDEN,\n              dst_pe=pid", "num_rows_cur_block * HIDDEN,\n              dst_pe=pid"),
            umbrella_text,
            False,
        ),
        (
            "outer T.address_of on T.st",
            mutate(py_text, "signal[ACT_POS * WORLD_SIZE + rank],", "T.address_of(signal[ACT_POS * WORLD_SIZE + rank]),").encode("utf-8"),
            mutate(lean_text, "signal[ACT_POS * WORLD_SIZE + rank],", "T.address_of(signal[ACT_POS * WORLD_SIZE + rank]),"),
            umbrella_text,
            False,
        ),
        (
            "missing program_accepted anchor",
            py_bytes,
            mutate(lean_text, "theorem program_accepted : program.accepted = Bool.true", "theorem prog_ok : Bool.true = Bool.true"),
            umbrella_text,
            True,
        ),
    ]
    for label, m_py, m_lean, m_umb, chk_hash in cases:
        try:
            check_correspondence(m_py, m_lean, m_umb, check_hash=chk_hash)
        except ValueError:
            continue
        raise SystemExit(f"self-test [{label}] unexpectedly passed")
    print(f"T04 self-test passed: all {len(cases)} negative mutations rejected.")


def main() -> int:
    py_bytes = PY_SOURCE.read_bytes()
    lean_text = LEAN_REF.read_text(encoding="utf-8")
    umbrella_text = LEAN_UMBRELLA.read_text(encoding="utf-8")
    check_correspondence(py_bytes, lean_text, umbrella_text, check_hash=True)
    check_reference()
    print("TileScale T04 (K6) source check passed: SHA-256, verbatim AST, 71e71457 conventions, Lean anchors, and 3-rank dispatch-combine reference.")
    if "--self-test" in sys.argv:
        self_test(py_bytes, lean_text, umbrella_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
