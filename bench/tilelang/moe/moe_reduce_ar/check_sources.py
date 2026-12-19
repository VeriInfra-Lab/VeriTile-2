#!/usr/bin/env python3
"""Source-correspondence checker for TileScale moe_reduce_ar (K-M.22 / #287).

Checks:
1. `moe_reduce_ar.py` parses with `ast.parse` and scans cleanly with `scripts/census/scan.py`.
2. Every TileScale kernel primitive, scope, semantic string, `T.get_block` argument order and
   element-count convention, and repaired host flag-reset order in `moe_reduce_ar.py` matches
   the expected AST structure at API pin `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`.
3. Every correspondence anchor between `moe_reduce_ar.py`, `Kernels.lean`, `Contract.lean`,
   and `REPORT.md` is present and consistent, and the pure-Python reference agrees with the
   concrete two-rank fixture in `Kernels.lean`.
4. With `--self-test`, verifies that 9 targeted source/correspondence mutations are rejected.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from scripts.census.scan import scan_source


EXPECTED_ANCHORS = [
    ("ts.ar.rank_query", "rankQuery_eq_dl"),
    ("ts.ar.prod_counter_add", "prodCounterAdd_lower"),
    ("ts.ar.prod_flag_publish", "prodFlagPublish_lower"),
    ("ts.ar.prod_counter_reset", "prodCounterReset_lower"),
    ("ts.ar.cons_flag_wait", "consFlagWait_lower"),
    ("ts.ar.cons_peer_ready_publish", "consPeerReadyPublish_lower"),
    ("ts.ar.cons_peer_ready_wait", "consPeerReadyWait_lower"),
    ("ts.ar.cons_get_block", "consGetBlock_lower"),
]


def _find_nested_func(tree: ast.AST, outer_name: str, inner_name: str) -> ast.FunctionDef:
    outer = [
        n for n in tree.body  # type: ignore[attr-defined]
        if isinstance(n, ast.FunctionDef) and n.name == outer_name
    ]
    assert len(outer) == 1, f"expected 1 outer function {outer_name}, found {len(outer)}"
    inner = [
        n for n in outer[0].body
        if isinstance(n, ast.FunctionDef) and n.name == inner_name
    ]
    assert len(inner) == 1, f"expected 1 inner function {outer_name}.{inner_name}, found {len(inner)}"
    return inner[0]


def _calls_by_name(node: ast.AST, target: str) -> list[ast.Call]:
    return [
        n for n in ast.walk(node)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == target
    ]


def _kw_str(call: ast.Call, name: str) -> str:
    for kw in call.keywords:
        if kw.arg == name:
            assert isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str), (
                f"keyword {name} in {ast.unparse(call)} must be a string literal"
            )
            return kw.value.value
    raise AssertionError(f"missing keyword {name!r} in {ast.unparse(call)}")


def _kw_unparse(call: ast.Call, name: str) -> str:
    for kw in call.keywords:
        if kw.arg == name:
            return ast.unparse(kw.value)
    raise AssertionError(f"missing keyword {name!r} in {ast.unparse(call)}")


def check_python_source(py_text: str) -> None:
    """Verify TileScale AST structure, census scan, sync primitives, and repaired host order."""
    tree = ast.parse(py_text, filename="moe_reduce_ar.py")

    # 1. Census scanner recognizes exactly both TileScale @T.prim_func kernels.
    records = scan_source(py_text, "bench/tilelang/moe/moe_reduce_ar/moe_reduce_ar.py")
    kernel_names = [r["function"] for r in records if r["kernel"]]
    assert kernel_names == [
        "moe_gather_ar_grouped_gemm_kernel.main",
        "reduce_topk_allreduce_kernel.main",
    ], f"unexpected census kernels: {kernel_names}"

    # 2. Producer grouped-GEMM kernel: repaired GPU acq_rel counter, GPU release flag, relaxed reset.
    prod = _find_nested_func(tree, "moe_gather_ar_grouped_gemm_kernel", "main")
    atom_adds = _calls_by_name(prod, "T.atom_add")
    assert len(atom_adds) == 1, f"expected 1 T.atom_add in producer, got {len(atom_adds)}"
    assert ast.unparse(atom_adds[0].args[0]) == "gemm_counter[group_id]", (
        f"producer T.atom_add must pass element directly without T.address_of: {ast.unparse(atom_adds[0].args[0])}"
    )
    assert _kw_str(atom_adds[0], "scope") == "gpu"
    assert _kw_str(atom_adds[0], "sem") == "acq_rel", "producer counter must use repaired acq_rel"

    prod_sts = _calls_by_name(prod, "T.st")
    assert len(prod_sts) == 2, f"expected 2 T.st calls in producer, got {len(prod_sts)}"
    st_pairs = [
        (ast.unparse(c.args[0]), ast.unparse(c.args[1]), _kw_str(c, "scope"), _kw_str(c, "sem"))
        for c in prod_sts
    ]
    assert (
        "gemm_done_flag[group_id]",
        "1",
        "gpu",
        "release",
    ) in st_pairs, f"missing producer ready-flag GPU release store: {st_pairs}"
    assert (
        "gemm_counter[group_id]",
        "0",
        "gpu",
        "relaxed",
    ) in st_pairs, f"missing producer counter reset store: {st_pairs}"

    # 3. Consumer reduce-topk + all-reduce kernel.
    cons = _find_nested_func(tree, "reduce_topk_allreduce_kernel", "main")
    assert len(_calls_by_name(cons, "T.get_rank")) == 1, "expected 1 T.get_rank() in consumer"
    assert len(_calls_by_name(cons, "T.get_num_ranks")) == 1, "expected 1 T.get_num_ranks() in consumer"

    get_blocks = _calls_by_name(cons, "T.get_block")
    assert len(get_blocks) == 1, f"expected 1 T.get_block in consumer, got {len(get_blocks)}"
    assert len(get_blocks[0].args) == 4
    src_arg = ast.unparse(get_blocks[0].args[0])
    dst_arg = ast.unparse(get_blocks[0].args[1])
    assert src_arg.startswith("T.address_of(symm_reduce_buffer["), (
        f"T.get_block arg 0 must be T.address_of(symm_reduce_buffer[...]), got {src_arg}"
    )
    assert dst_arg == "T.address_of(peer_stage[0, 0])", (
        f"T.get_block arg 1 must be T.address_of(peer_stage[0, 0]), got {dst_arg}"
    )
    assert ast.unparse(get_blocks[0].args[2]) == "BLOCK_M * BLOCK_N", (
        f"T.get_block size must be element count BLOCK_M * BLOCK_N, got {ast.unparse(get_blocks[0].args[2])}"
    )
    assert ast.unparse(get_blocks[0].args[3]) == "src_rank"

    waits = _calls_by_name(cons, "T.wait_eq")
    assert len(waits) == 2, f"expected 2 T.wait_eq calls in consumer, got {len(waits)}"
    wait_sigs = [
        (ast.unparse(c.args[0]), ast.unparse(c.args[1]), _kw_str(c, "scope"), _kw_str(c, "semantics"))
        for c in waits
    ]
    assert (
        "gemm_done_flag[n_chunk]",
        "1",
        "gpu",
        "acquire",
    ) in wait_sigs, f"missing consumer GPU acquire wait on gemm_done_flag: {wait_sigs}"
    assert (
        "topk_done_flag[rank, src_rank]",
        "1",
        "sys",
        "acquire",
    ) in wait_sigs, f"missing consumer SYS acquire wait on topk_done_flag: {wait_sigs}"

    cons_sts = _calls_by_name(cons, "T.st")
    assert len(cons_sts) == 1, f"expected 1 T.st in consumer, got {len(cons_sts)}"
    assert ast.unparse(cons_sts[0].args[0]) == "topk_done_flag[peer, rank]"
    assert ast.unparse(cons_sts[0].args[1]) == "1"
    assert _kw_str(cons_sts[0], "scope") == "sys", "cross-rank topk_done_flag store must use sys scope"
    assert _kw_str(cons_sts[0], "sem") == "release"
    assert _kw_unparse(cons_sts[0], "dst_pe") == "peer", (
        "cross-rank topk_done_flag T.st must pass dst_pe=peer (default dst_pe=-1 is local)"
    )

    # Must not rely on T.barrier_blocks (E-TS19 has no acquire on exit).
    assert not _calls_by_name(cons, "T.barrier_blocks"), (
        "consumer must use explicit sys release/acquire, not T.barrier_blocks"
    )

    # 4. Repaired D5 host reset order: all zero_() calls and barrier BEFORE reduce_stream.wait_stream(...).
    host_fns = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "run_moe_reduce_ar_tilescale"
    ]
    assert len(host_fns) == 1, "missing host launcher run_moe_reduce_ar_tilescale"
    host = host_fns[0]
    call_indices: dict[str, list[int]] = {}
    for idx, stmt in enumerate(host.body):
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            fn = ast.unparse(stmt.value.func)
            call_indices.setdefault(fn, []).append(idx)
    for req in (
        "ctx.gemm_counter.zero_",
        "ctx.gemm_done_flag.zero_",
        "ctx.topk_done_flag.zero_",
        "torch.distributed.barrier",
        "ctx.reduce_stream.wait_stream",
    ):
        assert req in call_indices, f"missing host call {req}"
    bar_pos = call_indices["torch.distributed.barrier"][0]
    wait_pos = call_indices["ctx.reduce_stream.wait_stream"][0]
    for z in ("ctx.gemm_counter.zero_", "ctx.gemm_done_flag.zero_", "ctx.topk_done_flag.zero_"):
        assert call_indices[z][0] < bar_pos < wait_pos, (
            f"repaired D5 host order violated: {z} ({call_indices[z][0]}) < "
            f"barrier ({bar_pos}) < wait_stream ({wait_pos})"
        )


def check_lean_and_report(kernels_text: str, contract_text: str, report_text: str) -> None:
    """Verify hand-written Lean transcription anchors, fixture agreement, and REPORT disclosures."""
    for anchor, thm in EXPECTED_ANCHORS:
        assert f"`{anchor}`" in kernels_text, f"missing anchor {anchor} in Kernels.lean"
        assert f"theorem {thm} " in kernels_text, f"missing theorem {thm} in Kernels.lean"
        assert f"`{anchor}`" in report_text, f"missing anchor {anchor} in REPORT.md"
        assert f"`{thm}`" in report_text, f"missing theorem {thm} in REPORT.md"

    # Explicit hand-written transcription / owner-deferred #1606 disclosure.
    assert "#1606" in kernels_text and "hand-written" in kernels_text.lower()
    assert "#1606" in contract_text and "hand-written" in contract_text.lower()
    assert "#1606" in report_text and "hand-written" in report_text.lower()

    # Check fixture agreement between moe_reduce_ar.py and Kernels.lean.
    spec = importlib.util.spec_from_file_location("ts_moe_reduce_ar", HERE / "moe_reduce_ar.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    got = mod.moe_reduce_ar_python_ref(mod.TWO_RANK_AR_FIXTURE)
    assert got == mod.TWO_RANK_AR_EXPECTED == [[13, 19], [13, 19]], (
        f"pure-Python reference mismatch: got {got}, expected {mod.TWO_RANK_AR_EXPECTED}"
    )
    for r in range(2):
        for c in range(2):
            pat = rf"\|\s*⟨{r},\s*_⟩,\s*⟨{c},\s*_⟩\s*=>\s*{mod.TWO_RANK_AR_EXPECTED[r][c]}\b"
            assert re.search(pat, kernels_text), (
                f"Kernels.lean fixtureExpected[{r}][{c}] != {mod.TWO_RANK_AR_EXPECTED[r][c]}"
            )


def run_self_test(py_text: str, kernels_text: str, contract_text: str, report_text: str) -> None:
    """Verify 9 negative controls are all rejected."""
    py_controls = [
        (
            "producer counter release instead of acq_rel",
            'scope="gpu",\n                    sem="acq_rel"',
            'scope="gpu",\n                    sem="release"',
        ),
        (
            "cross-rank topk_done_flag store downgraded to gpu",
            'scope="sys",\n                            sem="release"',
            'scope="gpu",\n                            sem="release"',
        ),
        (
            "cross-rank topk_done_flag store drops dst_pe=peer (local-store deadlock)",
            'sem="release",\n                            dst_pe=peer,',
            'sem="release",',
        ),
        (
            "T.get_block passes bytes instead of elements (overrun)",
            "BLOCK_M * BLOCK_N,\n                                src_rank,",
            "BLOCK_M * BLOCK_N * 2,\n                                src_rank,",
        ),
        (
            "T.get_block reverses src/dst operands (F1)",
            "T.get_block(\n                                T.address_of(\n                                    symm_reduce_buffer[\n                                        m_tile * BLOCK_M,\n                                        col_base + n_tile * BLOCK_N,\n                                    ]\n                                ),\n                                T.address_of(peer_stage[0, 0]),",
            "T.get_block(\n                                T.address_of(peer_stage[0, 0]),\n                                T.address_of(\n                                    symm_reduce_buffer[\n                                        m_tile * BLOCK_M,\n                                        col_base + n_tile * BLOCK_N,\n                                    ]\n                                ),",
        ),
        (
            "double T.address_of on T.wait_eq",
            "gemm_done_flag[n_chunk],\n                        1,",
            "T.address_of(gemm_done_flag[n_chunk]),\n                        1,",
        ),
        (
            "cross-rank topk_done_flag wait downgraded to gpu",
            'scope="sys",\n                            semantics="acquire"',
            'scope="gpu",\n                            semantics="acquire"',
        ),
        (
            "swapped host reset order (wait_stream before barrier)",
            "    torch.distributed.barrier()\n    ctx.reduce_stream.wait_stream(current_stream)",
            "    ctx.reduce_stream.wait_stream(current_stream)\n    torch.distributed.barrier()",
        ),
    ]
    for label, old, new in py_controls:
        assert old in py_text, f"self-test pattern not found for {label}"
        mutated = py_text.replace(old, new, 1)
        try:
            check_python_source(mutated)
        except AssertionError:
            continue
        raise AssertionError(f"negative control accepted by check_python_source: {label}")

    # Anchor mutation control on Kernels.lean
    mutated_kernels = kernels_text.replace("`ts.ar.cons_get_block`", "`ts.ar.broken_anchor`", 1)
    try:
        check_lean_and_report(mutated_kernels, contract_text, report_text)
    except AssertionError:
        pass
    else:
        raise AssertionError("negative control accepted by check_lean_and_report: broken anchor")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="also run negative mutation controls")
    args = parser.parse_args()

    py_text = (HERE / "moe_reduce_ar.py").read_text()
    kernels_text = (HERE / "Kernels.lean").read_text()
    contract_text = (HERE / "Contract.lean").read_text()
    report_text = (HERE / "REPORT.md").read_text()

    check_python_source(py_text)
    check_lean_and_report(kernels_text, contract_text, report_text)
    if args.self_test:
        run_self_test(py_text, kernels_text, contract_text, report_text)
        print("TileScale moe_reduce_ar source correspondence + 9 self-test controls: PASS")
    else:
        print("TileScale moe_reduce_ar source correspondence: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
