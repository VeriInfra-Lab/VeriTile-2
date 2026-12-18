#!/usr/bin/env python3
"""Source correspondence & AST checker for TileScale all_to_all_vdev_2d_offset (K-M.19, #284).

Verifies:
1. AST census via `scripts/census/scan.py` (exact TileScale call profile; zero `T.barrier_blocks`
   or `T.sync_blocks` per E-TS19).
2. Semantic AST checks on `all_to_all_vdev_2d_offset.py`:
   - Phase 2 plain peer-remapped metadata stores and `sys`/`release` + `sys`/`acquire` handshake;
   - Phase 3 & Phase 4 GPU-scope grid handoffs (`T.atom_add` release + `T.wait_eq` acquire);
   - Phase 4 `cw` two-loop separation (no `source_offset` writeback inside the `T.get_block` loop);
   - Phase 4 explicit `sys`/`release` + `sys`/`acquire` completion handshake on `comp_flags`.
3. Pure-Python reference `all_to_all_vdev_2d_offset_python_ref` agreement with `TWO_RANK_FIXTURE`
   (align=1, align=4, empty-row align=4, and combine route `rank_in_row=False`) and with the
   fixture constants transcribed in `Kernels.lean`.
4. Lean correspondence anchors across `Kernels.lean`, `Contract.lean`, and `Client.lean`
   (including `#1606` hand-written transcription notice, `reach := .global`, zero `open private`,
   and 100% `#axiomsClean` + `#print_trust_assumptions` coverage of public theorems).
5. `--self-test` mutates 6 checked invariants and asserts every mutation is rejected.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PY_SRC = HERE / "all_to_all_vdev_2d_offset.py"
KERNELS_LEAN = HERE / "Kernels.lean"
CONTRACT_LEAN = HERE / "Contract.lean"
CLIENT_LEAN = HERE / "Client.lean"

sys.path.insert(0, str(ROOT / "scripts/census"))
import scan as census_scan  # noqa: E402


EXPECTED_CENSUS_CALLS = {
    ("tilelang.language.Kernel", 1, ("threads",)): 1,
    ("tilelang.language.Tensor", 2, ()): 10,
    ("tilelang.language.address_of", 1, ()): 2,
    ("tilelang.language.alloc_var", 1, ()): 2,
    ("tilelang.language.atom_add", 2, ("scope", "sem")): 2,
    ("tilelang.language.get_block", 4, ()): 1,
    ("tilelang.language.get_num_ranks", 0, ()): 1,
    ("tilelang.language.get_rank", 0, ()): 1,
    ("tilelang.language.get_thread_binding", 1, ()): 1,
    ("tilelang.language.max", 2, ()): 1,
    ("tilelang.language.serial", 1, ()): 12,
    ("tilelang.language.st", 2, ("dst_pe", "scope", "sem")): 4,
    ("tilelang.language.sync_threads", 0, ()): 10,
    ("tilelang.language.wait_eq", 2, ("scope", "semantics")): 4,
}


def _kw_dict(call: ast.Call) -> dict[str, str]:
    return {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg is not None}


def check_census(py_text: str) -> None:
    records = census_scan.scan_source(py_text, str(PY_SRC.relative_to(ROOT)))
    assert len(records) == 1, f"expected 1 kernel record, got {len(records)}"
    rec = records[0]
    assert rec["function"] == "all_to_all_vdev_2d_offset_kernel.main", rec["function"]
    assert rec["kernel"] is True
    assert rec["decorators"] == ["tilelang.language.prim_func"], rec["decorators"]
    got_calls = {
        (c["name"], c["args"], tuple(c["kwargs"])): c["count"]
        for c in rec["calls"]
    }
    assert "tilelang.language.barrier_blocks" not in {k[0] for k in got_calls}, (
        "T.barrier_blocks is forbidden (E-TS19: no exit acquire)"
    )
    assert "tilelang.language.sync_blocks" not in {k[0] for k in got_calls}, (
        "T.sync_blocks is forbidden (unordered rendezvous)"
    )
    assert got_calls == EXPECTED_CENSUS_CALLS, (
        f"census call profile mismatch:\n  got:      {got_calls}\n  expected: {EXPECTED_CENSUS_CALLS}"
    )


def check_ast_semantics(py_text: str) -> None:
    tree = ast.parse(py_text)
    outer = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "all_to_all_vdev_2d_offset_kernel"
    )
    main_fn = next(
        n for n in outer.body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )

    st_calls: list[tuple[str, dict[str, str]]] = []
    wait_calls: list[tuple[str, dict[str, str]]] = []
    atom_calls: list[tuple[str, dict[str, str]]] = []
    get_block_calls: list[list[str]] = []

    calls_in_order = sorted(
        (n for n in ast.walk(main_fn) if isinstance(n, ast.Call)),
        key=lambda n: (n.lineno, n.col_offset),
    )
    for node in calls_in_order:
        fn_name = ast.unparse(node.func)
        if fn_name == "T.st":
            st_calls.append((ast.unparse(node.args[0]), _kw_dict(node)))
        elif fn_name == "T.wait_eq":
            wait_calls.append((ast.unparse(node.args[0]), _kw_dict(node)))
        elif fn_name == "T.atom_add":
            atom_calls.append((ast.unparse(node.args[0]), _kw_dict(node)))
        elif fn_name == "T.get_block":
            get_block_calls.append([ast.unparse(a) for a in node.args])

    expected_st = [
        ("out_splits[dst_offset]", {"scope": "'gpu'", "sem": "'weak'", "dst_pe": "peer"}),
        ("source_offset[dst_offset]", {"scope": "'gpu'", "sem": "'weak'", "dst_pe": "peer"}),
        ("meta_flags[rank]", {"scope": "'sys'", "sem": "'release'", "dst_pe": "peer"}),
        ("comp_flags[rank]", {"scope": "'sys'", "sem": "'release'", "dst_pe": "peer"}),
    ]
    assert st_calls == expected_st, f"T.st sites mismatch: {st_calls}"

    expected_wait = [
        ("meta_flags[peer]", {"scope": "'sys'", "semantics": "'acquire'"}),
        ("grid_barrier[0]", {"scope": "'gpu'", "semantics": "'acquire'"}),
        ("grid_barrier[1]", {"scope": "'gpu'", "semantics": "'acquire'"}),
        ("comp_flags[peer]", {"scope": "'sys'", "semantics": "'acquire'"}),
    ]
    assert wait_calls == expected_wait, f"T.wait_eq sites mismatch: {wait_calls}"

    expected_atom = [
        ("grid_barrier[0]", {"scope": "'gpu'", "sem": "'release'"}),
        ("grid_barrier[1]", {"scope": "'gpu'", "sem": "'release'"}),
    ]
    assert atom_calls == expected_atom, f"T.atom_add sites mismatch: {atom_calls}"

    assert get_block_calls == [[
        "T.address_of(send_data[src_row + j, 0])",
        "T.address_of(recv_data[dst_row + j, 0])",
        "token_stride",
        "peer",
    ]], f"T.get_block call mismatch: {get_block_calls}"

    # Verify cw two-loop separation: the `for` loop containing `T.get_block` must NOT assign
    # `source_offset[...]`, and a subsequent `for` loop must write `source_offset[task_id] = local_split_offset[task_id]`.
    with_node = next(n for n in main_fn.body if isinstance(n, ast.With))
    top_fors = [n for n in with_node.body if isinstance(n, ast.For)]
    assert len(top_fors) == 2, f"expected 2 top-level Phase 4 loops (pull + cw writeback), got {len(top_fors)}"
    pull_loop, wb_loop = top_fors
    assert any(
        isinstance(n, ast.Call) and ast.unparse(n.func) == "T.get_block"
        for n in ast.walk(pull_loop)
    ), "first Phase 4 loop must contain T.get_block"
    pull_writes_src_off = [
        ast.unparse(n)
        for n in ast.walk(pull_loop)
        if isinstance(n, ast.Assign)
        and any(ast.unparse(t).startswith("source_offset[") for t in n.targets)
    ]
    assert not pull_writes_src_off, (
        f"cw violation: source_offset writeback inside T.get_block loop: {pull_writes_src_off}"
    )
    wb_writes = [
        ast.unparse(n)
        for n in ast.walk(wb_loop)
        if isinstance(n, ast.Assign)
        and any(ast.unparse(t) == "source_offset[task_id]" for t in n.targets)
    ]
    assert wb_writes == ["source_offset[task_id] = local_split_offset[task_id]"], (
        f"second Phase 4 cw writeback loop mismatch: {wb_writes}"
    )


def _load_py_module():
    spec = importlib.util.spec_from_file_location("tilescale_a2a_vdev_2d", PY_SRC)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_python_ref_and_fixture(kernels_text: str) -> None:
    mod = _load_py_module()
    fix = mod.TWO_RANK_FIXTURE
    got = mod.all_to_all_vdev_2d_offset_python_ref(
        fix["in_splits"],
        fix["send_data"],
        fix["num_experts_per_rank"],
        fix["token_stride"],
        rank_in_row=fix["rank_in_row"],
        has_input_off=fix["has_input_off"],
        major_align=fix["major_align"],
    )
    assert got == fix["expected"], f"python ref mismatch: {got}"

    got_align4 = mod.all_to_all_vdev_2d_offset_python_ref(
        fix["in_splits"],
        fix["send_data"],
        fix["num_experts_per_rank"],
        fix["token_stride"],
        rank_in_row=fix["rank_in_row"],
        has_input_off=fix["has_input_off"],
        major_align=4,
    )
    assert got_align4["local_split_offset"] == fix["expected_aligned_4"]["local_split_offset"]
    assert mod.exclusive_prefix_scan_ref([0, 0, 1, 1], 2, 2, major_align=4) == [0, 0, 4, 5]

    # Combine route (`rank_in_row = False`) round-trip check on the dispatch outputs.
    combine = mod.all_to_all_vdev_2d_offset_python_ref(
        got["out_splits"],
        got["recv_data"],
        fix["num_experts_per_rank"],
        fix["token_stride"],
        rank_in_row=False,
        has_input_off=True,
        in_offsets_per_rank=got["local_split_offset"],
        major_align=1,
    )
    assert combine["out_splits"] == fix["in_splits"], "combine route out_splits round-trip failed"
    assert combine["recv_data"] == fix["send_data"], "combine route recv_data round-trip failed"

    # Cross-check Lean fixture constants against Python TWO_RANK_FIXTURE.
    lean_checks = [
        ("fixtureInSplits", f"[[1, 2, 0, 1], [2, 0, 1, 1]]"),
        ("expectedInOffsets", f"[[0, 1, 3, 3], [0, 2, 2, 3]]"),
        ("expectedOutSplits", f"[[1, 2, 2, 0], [0, 1, 1, 1]]"),
        ("expectedSourceOffsetsPreWb", f"[[0, 0, 1, 2], [3, 2, 3, 3]]"),
        ("expectedLocalOffsets", f"[[0, 1, 3, 5], [0, 0, 1, 2]]"),
        ("expectedLocalOffsetsAlign4", f"[[0, 1, 4, 6], [0, 0, 4, 5]]"),
        ("expectedRecvData", "[[11, 12, 51, 52, 53, 54, 21, 22, 23, 24],\n   [61, 62, 31, 32, 71, 72]]"),
    ]
    for name, expected_lit in lean_checks:
        assert f"def {name}" in kernels_text and expected_lit in kernels_text, (
            f"Kernels.lean missing expected fixture literal for {name}: {expected_lit}"
        )


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return re.sub(r"--[^\n]*", "", text)


def check_lean_anchors(kernels_text: str, contract_text: str, client_text: str) -> None:
    assert "#1606" in kernels_text and "hand-written Lean transcription" in kernels_text
    assert "def apiPin : Mem.Source := .tileScale71e7145" in kernels_text
    for kname in (
        "reflect_kernel phase1OutgoingScanKernel",
        "reflect_kernel phase2MetadataTransposeKernel",
        "reflect_kernel phase3IncomingScanKernel",
        "reflect_kernel phase4PullAndWritebackKernel",
    ):
        assert kname in kernels_text, f"missing {kname} in Kernels.lean"

    contract_code = _strip_lean_comments(contract_text)
    client_code = _strip_lean_comments(client_text)
    assert "reach := .global" in contract_code, "Contract.lean must use reach := .global"
    assert "CountingEdge" not in contract_code, "Contract.lean must not introduce CountingEdge"

    assert "open private" not in client_code, "Client.lean must not use `open private`"
    assert "runTwoRankInterp" in client_code and "twoRankReport" in client_code

    # Every public theorem in Kernels.lean and Contract.lean must have both `#axiomsClean`
    # and `#print_trust_assumptions` in Client.lean.
    thm_re = re.compile(r"^theorem\s+([A-Za-z_][A-Za-z0-9_']*)\b", re.M)
    public_thms = thm_re.findall(kernels_text) + thm_re.findall(contract_text)
    assert len(public_thms) >= 35, f"unexpectedly few public theorems: {len(public_thms)}"
    for thm in public_thms:
        assert f"#axiomsClean {thm}" in client_text, f"Client.lean missing #axiomsClean {thm}"
        assert f"#print_trust_assumptions {thm}" in client_text, (
            f"Client.lean missing #print_trust_assumptions {thm}"
        )


def run(py_text: str, kernels_text: str, contract_text: str, client_text: str) -> None:
    check_census(py_text)
    check_ast_semantics(py_text)
    check_python_ref_and_fixture(kernels_text)
    check_lean_anchors(kernels_text, contract_text, client_text)


def self_test(py_text: str, kernels_text: str, contract_text: str, client_text: str) -> None:
    mutations = [
        (
            "downgrade meta_flags release scope sys->gpu",
            py_text.replace(
                'T.st(meta_flags[rank], 1, scope="sys", sem="release", dst_pe=peer)',
                'T.st(meta_flags[rank], 1, scope="gpu", sem="release", dst_pe=peer)',
                1,
            ),
            kernels_text,
            contract_text,
            client_text,
        ),
        (
            "downgrade meta_flags wait semantics acquire->volatile",
            py_text.replace(
                'T.wait_eq(meta_flags[peer], 1, scope="sys", semantics="acquire")',
                'T.wait_eq(meta_flags[peer], 1, scope="sys", semantics="volatile")',
                1,
            ),
            kernels_text,
            contract_text,
            client_text,
        ),
        (
            "introduce forbidden T.barrier_blocks (E-TS19)",
            py_text.replace(
                "T.sync_threads()\n            if tx == 0:\n                T.atom_add(grid_barrier[0]",
                "T.barrier_blocks(grid_barrier[0])\n            if tx == 0:\n                T.atom_add(grid_barrier[0]",
                1,
            ),
            kernels_text,
            contract_text,
            client_text,
        ),
        (
            "merge source_offset writeback inside T.get_block loop (break cw)",
            py_text.replace(
                "                    if split_cnt > 0:\n                        for j in T.serial(split_cnt):\n                            T.get_block(\n                                T.address_of(send_data[src_row + j, 0]),\n                                T.address_of(recv_data[dst_row + j, 0]),\n                                token_stride,\n                                peer,\n                            )",
                "                    if split_cnt > 0:\n                        for j in T.serial(split_cnt):\n                            T.get_block(\n                                T.address_of(send_data[src_row + j, 0]),\n                                T.address_of(recv_data[dst_row + j, 0]),\n                                token_stride,\n                                peer,\n                            )\n                    source_offset[task_id] = dst_row",
                1,
            ),
            kernels_text,
            contract_text,
            client_text,
        ),
        (
            "reverse T.get_block src/dst operands (F1)",
            py_text.replace(
                "T.address_of(send_data[src_row + j, 0]),\n                                T.address_of(recv_data[dst_row + j, 0]),",
                "T.address_of(recv_data[dst_row + j, 0]),\n                                T.address_of(send_data[src_row + j, 0]),",
                1,
            ),
            kernels_text,
            contract_text,
            client_text,
        ),
        (
            "drop T.address_of wrapper on T.get_block (F2)",
            py_text.replace(
                "T.address_of(send_data[src_row + j, 0]),",
                "send_data[src_row + j, 0],",
                1,
            ),
            kernels_text,
            contract_text,
            client_text,
        ),
        (
            "pass runtime split_cnt * token_stride to T.get_block (F3)",
            py_text.replace(
                "token_stride,\n                                peer,",
                "split_cnt * token_stride,\n                                peer,",
                1,
            ),
            kernels_text,
            contract_text,
            client_text,
        ),
        (
            "fixture mismatch in Kernels.lean",
            py_text,
            kernels_text.replace("[[1, 2, 0, 1], [2, 0, 1, 1]]", "[[1, 2, 1, 1], [2, 0, 1, 1]]", 1),
            contract_text,
            client_text,
        ),
        (
            "open private introduced in Client.lean",
            py_text,
            kernels_text,
            contract_text,
            client_text + "\nopen private foo from VeriTile.Dist.Event.Instances\n",
        ),
    ]
    for label, m_py, m_k, m_c, m_cl in mutations:
        assert (m_py, m_k, m_c, m_cl) != (py_text, kernels_text, contract_text, client_text), (
            f"self-test mutation did not apply: {label}"
        )
        try:
            run(m_py, m_k, m_c, m_cl)
        except AssertionError:
            print(f"self-test [{label}]: rejected ok")
            continue
        raise SystemExit(f"self-test [{label}]: UNEXPECTEDLY ACCEPTED")


def main() -> None:
    py_text = PY_SRC.read_text(encoding="utf-8")
    kernels_text = KERNELS_LEAN.read_text(encoding="utf-8")
    contract_text = CONTRACT_LEAN.read_text(encoding="utf-8")
    client_text = CLIENT_LEAN.read_text(encoding="utf-8")
    run(py_text, kernels_text, contract_text, client_text)
    print(
        "check_sources.py: census ok, AST semantics ok, cw two-loop separation ok, "
        "pure-Python ref & Lean fixture ok, 100% axiom/trust audit anchors ok"
    )
    if "--self-test" in sys.argv:
        self_test(py_text, kernels_text, contract_text, client_text)
        print("check_sources.py: all 9 self-test negative mutations rejected")


if __name__ == "__main__":
    main()
