#!/usr/bin/env python3
"""Verify TileScale Tutorial 02 (K2) source digest, AST correspondence, conventions, and reference."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY_SOURCE = HERE / "intra_node_allgather.py"
LEAN_REF = HERE / "References" / "K2AllGather.lean"
LEAN_UMBRELLA = HERE / "References.lean"

EXPECTED_SHA256 = "8836835e4cb891da501d97719750de03b4cac64643e2b04ef95a10735cff0854"

sys.path.insert(0, str(HERE.parent / "T01"))
import check_sources as t01_reader  # noqa: E402


def check_conventions(py_fn: ast.FunctionDef, _py_text: str) -> None:
    fn_code = ast.unparse(py_fn)
    for forbidden in ("nvshmem", "libshmem", "barrier_blocks", "sync_blocks", "sizeof"):
        if forbidden in fn_code:
            raise ValueError(f"forbidden token {forbidden!r} in TileScale kernel")

    st_calls: list[ast.Call] = []
    put_calls: list[ast.Call] = []
    for node in ast.walk(py_fn):
        if isinstance(node, ast.Call):
            cname = t01_reader._call_name(node)
            if cname == "T.st":
                st_calls.append(node)
            elif cname == "T.put_block":
                put_calls.append(node)

    if len(st_calls) != 1 or len(put_calls) != 1:
        raise ValueError(f"unexpected call counts: st={len(st_calls)}, put_block={len(put_calls)}")

    st = st_calls[0]
    if not st.args or t01_reader._is_address_of(st.args[0]):
        raise ValueError("T.st must take indexed buffer element directly, not T.address_of")
    kw = t01_reader._kwarg_map(st)
    if ast.unparse(kw.get("scope", ast.Constant(None))) != "'sys'":
        raise ValueError("K2 T.st must use scope='sys'")
    if ast.unparse(kw.get("sem", ast.Constant(None))) != "'release'":
        raise ValueError("K2 T.st must use sem='release'")
    if ast.unparse(kw.get("dst_pe", ast.Constant(None))) != "peer":
        raise ValueError("K2 T.st must pass dst_pe=peer")

    put = put_calls[0]
    if len(put.args) < 3 or not (t01_reader._is_address_of(put.args[0]) and t01_reader._is_address_of(put.args[1])):
        raise ValueError("T.put_block must wrap src and dst in T.address_of(...)")
    if ast.unparse(put.args[2]) != "M_PER_RANK * N":
        raise ValueError(f"K2 T.put_block size must be M_PER_RANK * N, got {ast.unparse(put.args[2])!r}")
    if ast.unparse(t01_reader._kwarg_map(put).get("dst_pe", ast.Constant(None))) != "peer":
        raise ValueError("K2 T.put_block must pass dst_pe=peer")


def check_lean_anchors(lean_text: str, umbrella_text: str) -> None:
    if "import bench.tilelang.tutorials.T02.References.K2AllGather" not in umbrella_text:
        raise ValueError("References.lean must import K2AllGather")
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
    ):
        if token not in lean_text:
            raise ValueError(f"K2AllGather.lean missing anchor {token!r}")
    for forbidden in ("open private", "sorry", "def launch", "Launch PC"):
        if forbidden in lean_text:
            raise ValueError(f"K2AllGather.lean contains forbidden token {forbidden!r}")


def check_correspondence(py_bytes: bytes, lean_text: str, umbrella_text: str, check_hash: bool = True) -> None:
    if check_hash and hashlib.sha256(py_bytes).hexdigest() != EXPECTED_SHA256:
        raise ValueError(f"{PY_SOURCE.name}: SHA-256 digest mismatch")
    py_text = py_bytes.decode("utf-8")
    py_mod = ast.parse(py_text)
    py_fn = t01_reader.extract_function(py_mod, "all_gather_2d_put_block_kernel")
    check_conventions(py_fn, py_text)

    block = t01_reader.extract_tilescale_block(lean_text, "program")
    converted = t01_reader.tilescale_suite_to_python(block)
    lean_mod = ast.parse(converted)
    lean_fn = t01_reader.extract_function(lean_mod, "all_gather_2d_put_block_kernel")
    if ast.dump(py_fn) != ast.dump(lean_fn):
        raise ValueError(
            "AST mismatch between intra_node_allgather.py and K2AllGather.lean:\n"
            f"--- Python ---\n{ast.unparse(py_fn)}\n"
            f"--- Lean ---\n{ast.unparse(lean_fn)}"
        )
    check_lean_anchors(lean_text, umbrella_text)


def check_reference() -> None:
    spec = importlib.util.spec_from_file_location("ts_t02_allgather", PY_SOURCE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    local_slices = [
        [[10 * r + row, 10 * r + row + 1] for row in range(2)]
        for r in range(4)
    ]
    res = mod.reference_intra_node_allgather(local_slices, dispatch_block_num=3, signal_target=1)
    golden = [row for rank_rows in local_slices for row in rank_rows]
    if res["self_puts"] != 0:
        raise ValueError(f"repaired dispatch must issue 0 self-puts, got {res['self_puts']}")
    for r in range(4):
        if res["ag_buffers"][r] != golden:
            raise ValueError(f"rank {r} allgather output mismatch")
        if res["signals"][r] != [1, 1, 1, 1]:
            raise ValueError(f"rank {r} signal vector mismatch: {res['signals'][r]}")

    # Control: dispatch_block_num == world_size issues self-puts on every rank.
    ctrl = mod.reference_intra_node_allgather(local_slices, dispatch_block_num=4, signal_target=1)
    if ctrl["self_puts"] != 4:
        raise ValueError(f"expected 4 self-puts in unrepaired dispatch control, got {ctrl['self_puts']}")


def self_test(py_bytes: bytes, lean_text: str, umbrella_text: str) -> None:
    py_text = py_bytes.decode("utf-8")
    mutate = t01_reader._mutate_once
    cases = [
        ("sha256 pin mismatch", (py_text + "\n# changed\n").encode("utf-8"), lean_text, umbrella_text, True),
        ("AST operand mismatch in Lean", py_bytes, mutate(lean_text, "dst_pe=peer", "dst_pe=pid"), umbrella_text, True),
        (
            "weakened T.st scope sys->gpu",
            mutate(py_text, 'scope="sys"', 'scope="gpu"').encode("utf-8"),
            mutate(lean_text, 'scope="sys"', 'scope="gpu"'),
            umbrella_text,
            False,
        ),
        (
            "byte-scaled T.put_block size",
            mutate(py_text, "M_PER_RANK * N,", "M_PER_RANK * N * 2,").encode("utf-8"),
            mutate(lean_text, "M_PER_RANK * N,", "M_PER_RANK * N * 2,"),
            umbrella_text,
            False,
        ),
        (
            "outer T.address_of on T.st",
            mutate(py_text, "signal_buffer[rank],", "T.address_of(signal_buffer[rank]),").encode("utf-8"),
            mutate(lean_text, "signal_buffer[rank],", "T.address_of(signal_buffer[rank]),"),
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
    print(f"T02 self-test passed: all {len(cases)} negative mutations rejected.")


def main() -> int:
    py_bytes = PY_SOURCE.read_bytes()
    lean_text = LEAN_REF.read_text(encoding="utf-8")
    umbrella_text = LEAN_UMBRELLA.read_text(encoding="utf-8")
    check_correspondence(py_bytes, lean_text, umbrella_text, check_hash=True)
    check_reference()
    print("TileScale T02 (K2) source check passed: SHA-256, verbatim AST, 71e71457 conventions, Lean anchors, and 4-rank reference.")
    if "--self-test" in sys.argv:
        self_test(py_bytes, lean_text, umbrella_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
