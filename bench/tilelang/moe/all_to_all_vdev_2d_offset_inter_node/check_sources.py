#!/usr/bin/env python3
"""Source correspondence & AST checker for TileScale all_to_all_vdev_2d_offset_inter_node (K-M.21, #286).

Verifies:
1. AST census via `scripts/census/scan.py` (exact 3-kernel call profile; zero `T.barrier_blocks`
   or `T.sync_blocks` per E-TS19).
2. Semantic AST checks on `all_to_all_vdev_2d_offset_inter_node.py`:
   - `TL_ENABLE_FAST_MATH: False` on every `@tilelang.jit` entry;
   - Both `has_input_off` routes (`if has_input_off == 0:` dynamic Phase 1 scan);
   - Exact `T.st` sites (weak peer stores, `.sys`/`release` cross-rank flags, `.gpu`/`release`
     intra-rank grid flags), `T.wait_eq` sites (`.sys`/`acquire` + `.gpu`/`acquire`),
     `T.put_block` (Hop-1 & Hop-2), and `T.get_block` (Phase 4 local pull);
   - Explicit project-authored notice (not vendored from upstream TileScale `71e71457`).
3. Pure-Python reference `all_to_all_vdev_2d_offset_inter_node_python_ref` agreement with
   `INTER_NODE_2X2_FIXTURE` on BOTH `has_input_off = False` and `has_input_off = True`, and
   exact correspondence with `fixtureParams` in `Negative.lean`.
4. Lean anchors across `Kernels.lean`, `Model.lean`, `Correctness.lean`, `Negative.lean`,
   `Check.lean`, and `REPORT.md` (`DL-31` + `A14`, `tsStepNext_matches_lowerings`,
   `reach := .global`, zero `CountingEdge`, zero `open private` in `Check.lean`, zero
   `native_decide`, and `#axiomsClean` + `#print_trust_assumptions` coverage).
5. `--self-test` mutates 9 checked invariants and asserts every mutation is rejected.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PY_SRC = HERE / "all_to_all_vdev_2d_offset_inter_node.py"
KERNELS_LEAN = HERE / "Kernels.lean"
MODEL_LEAN = HERE / "Model.lean"
CORRECTNESS_LEAN = HERE / "Correctness.lean"
NEGATIVE_LEAN = HERE / "Negative.lean"
CHECK_LEAN = HERE / "Check.lean"
REPORT_MD = HERE / "REPORT.md"

sys.path.insert(0, str(ROOT / "scripts/census"))
import scan as census_scan  # noqa: E402


EXPECTED_MAIN_CALLS = {
    ("tilelang.language.Kernel", 1, ("threads",)): 1,
    ("tilelang.language.Tensor", 2, ()): 17,
    ("tilelang.language.address_of", 1, ()): 6,
    ("tilelang.language.alloc_var", 1, ()): 3,
    ("tilelang.language.get_block", 4, ()): 1,
    ("tilelang.language.get_num_ranks", 0, ()): 1,
    ("tilelang.language.get_rank", 0, ()): 1,
    ("tilelang.language.get_thread_binding", 1, ()): 1,
    ("tilelang.language.put_block", 3, ("dst_pe",)): 2,
    ("tilelang.language.serial", 1, ()): 18,
    ("tilelang.language.st", 2, ("dst_pe", "scope", "sem")): 8,
    ("tilelang.language.st", 2, ("scope", "sem")): 3,
    ("tilelang.language.sync_threads", 0, ()): 14,
    ("tilelang.language.wait_eq", 2, ("scope", "semantics")): 7,
}


def _kw_dict(call: ast.Call) -> dict[str, str]:
    return {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg is not None}


def check_census(py_text: str) -> None:
    records = census_scan.scan_source(py_text, str(PY_SRC.relative_to(ROOT)))
    by_fn = {r["function"]: r for r in records}
    expected_fns = {
        "local_prefix_scan",
        "local_row_copy",
        "all_to_all_vdev_2d_offset_inter_node.main",
    }
    assert set(by_fn.keys()) == expected_fns, f"unexpected kernel set: {set(by_fn.keys())}"
    rec = by_fn["all_to_all_vdev_2d_offset_inter_node.main"]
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
    assert got_calls == EXPECTED_MAIN_CALLS, (
        f"census call profile mismatch:\n  got:      {got_calls}\n  expected: {EXPECTED_MAIN_CALLS}"
    )


def check_ast_semantics(py_text: str) -> None:
    assert "Project-authored TileScale" in py_text and "71e71457" in py_text, (
        "missing project-authored / API-pin 71e71457 provenance notice"
    )
    tree = ast.parse(py_text)

    # Every @tilelang.jit kernel must explicitly set TL_ENABLE_FAST_MATH: False
    jit_fns = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"local_prefix_scan", "local_row_copy", "all_to_all_vdev_2d_offset_inter_node"}
    ]
    assert len(jit_fns) == 3, f"expected 3 jit functions, got {len(jit_fns)}"
    for fn in jit_fns:
        dec_strs = [ast.unparse(d) for d in fn.decorator_list]
        assert any("TL_ENABLE_FAST_MATH: False" in ds for ds in dec_strs), (
            f"{fn.name} missing TL_ENABLE_FAST_MATH: False decorator: {dec_strs}"
        )

    outer = next(n for n in jit_fns if n.name == "all_to_all_vdev_2d_offset_inter_node")
    main_fn = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "main")

    # Verify `if not HAS_INPUT_OFF:` Phase 1 scan branch exists
    has_io_guard = any(
        isinstance(n, ast.If) and ast.unparse(n.test) == "not HAS_INPUT_OFF"
        for n in ast.walk(main_fn)
    )
    assert has_io_guard, "missing `if not HAS_INPUT_OFF:` Phase 1 scan branch"

    st_calls: list[tuple[str, dict[str, str]]] = []
    wait_calls: list[tuple[str, dict[str, str]]] = []
    put_calls: list[tuple[list[str], dict[str, str]]] = []
    get_calls: list[list[str]] = []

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
        elif fn_name == "T.put_block":
            put_calls.append(([ast.unparse(a) for a in node.args], _kw_dict(node)))
        elif fn_name == "T.get_block":
            get_calls.append([ast.unparse(a) for a in node.args])

    expected_st = [
        ("ts_grid_flags[pid]", {"scope": "'gpu'", "sem": "'release'"}),
        ("recv_splits_offsets[rank]", {"scope": "'gpu'", "sem": "'weak'", "dst_pe": "d"}),
        ("recv_splits_offsets[WORLD_SIZE + rank]", {"scope": "'gpu'", "sem": "'weak'", "dst_pe": "d"}),
        ("ts_meta_flags[rank]", {"scope": "'sys'", "sem": "'release'", "dst_pe": "d"}),
        ("ts_fwd_flags[local_rank]", {"scope": "'sys'", "sem": "'release'", "dst_pe": "dst_rank"}),
        ("ts_relay_splits[node_id * LOCAL_WORLD_SIZE + lr]", {"scope": "'gpu'", "sem": "'weak'", "dst_pe": "tgt_relay"}),
        ("ts_relay_offsets[node_id * LOCAL_WORLD_SIZE + lr]", {"scope": "'gpu'", "sem": "'weak'", "dst_pe": "tgt_relay"}),
        ("ts_relay_flags[node_id]", {"scope": "'sys'", "sem": "'release'", "dst_pe": "tgt_relay"}),
        ("ts_grid_flags[2 + pid]", {"scope": "'gpu'", "sem": "'release'"}),
        ("ts_grid_flags[4 + pid]", {"scope": "'gpu'", "sem": "'release'"}),
        ("ts_comp_flags[rank]", {"scope": "'sys'", "sem": "'release'", "dst_pe": "d"}),
    ]
    assert st_calls == expected_st, f"T.st sites mismatch:\n  got:      {st_calls}\n  expected: {expected_st}"

    expected_wait = [
        ("ts_grid_flags[1 - pid]", {"scope": "'gpu'", "semantics": "'acquire'"}),
        ("ts_meta_flags[src]", {"scope": "'sys'", "semantics": "'acquire'"}),
        ("ts_relay_flags[sn]", {"scope": "'sys'", "semantics": "'acquire'"}),
        ("ts_grid_flags[2 + (1 - pid)]", {"scope": "'gpu'", "semantics": "'acquire'"}),
        ("ts_fwd_flags[pid]", {"scope": "'sys'", "semantics": "'acquire'"}),
        ("ts_grid_flags[4 + (1 - pid)]", {"scope": "'gpu'", "semantics": "'acquire'"}),
        ("ts_comp_flags[src]", {"scope": "'sys'", "semantics": "'acquire'"}),
    ]
    assert wait_calls == expected_wait, f"T.wait_eq sites mismatch:\n  got:      {wait_calls}\n  expected: {expected_wait}"

    assert len(put_calls) == 2, f"expected 2 T.put_block sites (Hop-1 + Hop-2), got {len(put_calls)}"
    assert put_calls[0][1] == {"dst_pe": "dst_rank"}, f"Hop-2 T.put_block dst_pe mismatch: {put_calls[0]}"
    assert put_calls[1][1] == {"dst_pe": "tgt_relay"}, f"Hop-1 T.put_block dst_pe mismatch: {put_calls[1]}"
    assert len(get_calls) == 1, f"expected 1 T.get_block site (Phase 4 pull), got {len(get_calls)}"


def _load_py_module():
    spec = importlib.util.spec_from_file_location("tilescale_a2a_vdev_2d_internode", PY_SRC)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_python_ref_and_fixture(neg_text: str) -> None:
    mod = _load_py_module()
    f = mod.INTER_NODE_2X2_FIXTURE
    res_false = mod.all_to_all_vdev_2d_offset_inter_node_python_ref(
        f["in_splits"], f["input"], f["local_world_size"], f["max_num_token"], f["token_len_elem"],
        has_input_off=False,
    )
    res_true = mod.all_to_all_vdev_2d_offset_inter_node_python_ref(
        f["in_splits"], f["input"], f["local_world_size"], f["max_num_token"], f["token_len_elem"],
        has_input_off=True, in_offsets_per_rank=f["expected"]["in_offsets"],
    )
    for key, val in f["expected"].items():
        assert res_false[key] == val, f"has_input_off=False mismatch on {key}"
        assert res_true[key] == val, f"has_input_off=True mismatch on {key}"

    # Verify Lean fixtureParams in Negative.lean matches INTER_NODE_2X2_FIXTURE counts
    for row_idx, row in enumerate(f["in_splits"]):
        expected_row = " ".join(f"| {row_idx}, {col} => {val}" for col, val in enumerate(row))
        assert expected_row in neg_text, f"Negative.lean missing fixtureParams row {row_idx}: {expected_row}"


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return re.sub(r"--[^\n]*", "", text)


def check_lean_anchors(
    kernels_text: str,
    model_text: str,
    corr_text: str,
    neg_text: str,
    check_text: str,
    report_text: str,
) -> None:
    assert "apiPin" in kernels_text and "tileScale71e7145" in kernels_text
    assert "localPrefixScanProgram_accepted" in kernels_text
    assert "localRowCopyProgram_accepted" in kernels_text
    assert "interNodeProgram_fastMath" in kernels_text
    assert "interNodeProgram_ast_call_census" in kernels_text

    # DL-31 and A14 must be explicitly named in Model.lean and REPORT.md
    for label, text in [("Model.lean", model_text), ("REPORT.md", report_text)]:
        assert "DL-31" in text and "A14" in text, f"{label} must explicitly name both DL-31 and A14"

    assert "theorem tsStepNext_matches_lowerings" in model_text, (
        "Model.lean missing exhaustive tsStepNext_matches_lowerings"
    )
    model_code = _strip_lean_comments(model_text)
    assert "reach := .global" in model_code, "Model.lean must use reach := .global"
    assert "CountingEdge" not in model_code, "Model.lean must not introduce CountingEdge"

    check_code = _strip_lean_comments(check_text)
    assert "open private" not in check_code, "Check.lean must not use `open private`"

    for name, text in [
        ("Kernels.lean", kernels_text),
        ("Model.lean", model_text),
        ("Correctness.lean", corr_text),
        ("Negative.lean", neg_text),
        ("Check.lean", check_text),
    ]:
        code = _strip_lean_comments(text)
        assert "native_decide" not in code, f"{name} must not use native_decide"
        assert not re.search(r"\b(sorry|admit)\b", code), f"{name} contains sorry/admit"

    # Public theorems in Check.lean must pin #axiomsClean and #print_trust_assumptions
    thm_re = re.compile(r"^theorem\s+([A-Za-z_][A-Za-z0-9_']*)\b", re.M)
    check_thms = thm_re.findall(check_text)
    assert len(check_thms) >= 4, f"expected >= 4 witnesses in Check.lean, got {len(check_thms)}"
    for thm in check_thms:
        assert f"#axiomsClean {thm}" in check_text, f"Check.lean missing #axiomsClean {thm}"
        assert f"#print_trust_assumptions {thm}" in check_text, (
            f"Check.lean missing #print_trust_assumptions {thm}"
        )



def extract_tilescale_block(lean_text: str, def_name: str) -> str:
    """Extract the balanced body of `def <def_name> : Program := tilescale { ... }`."""
    pat = re.compile(rf"\bdef\s+{re.escape(def_name)}\s*:\s*Program\s*:=\s*tilescale\s*\{{")
    matches = list(pat.finditer(lean_text))
    assert len(matches) == 1, f"expected 1 tilescale quotation for {def_name}, found {len(matches)}"
    start = matches[0].end()
    depth = 1
    in_str = False
    esc = False
    i = start
    while i < len(lean_text) and depth > 0:
        ch = lean_text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return lean_text[start:i]
        i += 1
    raise AssertionError(f"unclosed tilescale quotation for {def_name}")


def _tilescale_block_to_python(block: str) -> str:
    """Convert braced/semicolon `tilescale { ... }` syntax to indented Python for AST equality."""
    lines: list[str] = []
    indent = 0
    buf: list[str] = []
    paren_depth = 0
    in_str: str | None = None
    esc = False

    def flush() -> None:
        text = "".join(buf).strip()
        buf.clear()
        if not text:
            return
        m = re.match(r"^(@[A-Za-z0-9_.]+(?:\([^)]*\))?)\s+(def\s+.*)$", text, re.DOTALL)
        if m:
            lines.append("    " * indent + m.group(1))
            lines.append("    " * indent + m.group(2))
        else:
            lines.append("    " * indent + text)

    for ch in block:
        if in_str is not None:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'"):
            in_str = ch
            buf.append(ch)
            continue
        if ch in "([":
            paren_depth += 1
            buf.append(ch)
            continue
        if ch in ")]":
            paren_depth -= 1
            buf.append(ch)
            continue
        if paren_depth > 0:
            buf.append(" " if ch == "\n" else ch)
            continue
        if ch == "{":
            flush()
            indent += 1
            continue
        if ch == "}":
            flush()
            indent -= 1
            continue
        if ch == ";":
            flush()
            continue
        if ch == "\n":
            cur = "".join(buf).strip()
            if cur.startswith("@") and paren_depth == 0:
                flush()
            else:
                buf.append(" ")
            continue
        buf.append(ch)
    flush()
    return "\n".join(lines) + "\n"


def _strip_docstrings(node: ast.AST) -> None:
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (
                n.body
                and isinstance(n.body[0], ast.Expr)
                and isinstance(n.body[0].value, ast.Constant)
                and isinstance(n.body[0].value.value, str)
            ):
                n.body = n.body[1:]


def check_quotation_correspondence(py_text: str, kernels_text: str) -> None:
    """Fingerprint Kernels.lean::interNodeProgram against all_to_all_vdev_2d_offset_inter_node.py via exact AST equality."""
    block = extract_tilescale_block(kernels_text, "interNodeProgram")
    lean_py = _tilescale_block_to_python(block)
    try:
        lean_mod = ast.parse(lean_py)
    except SyntaxError as exc:
        raise AssertionError(f"failed to parse Kernels.lean interNodeProgram quotation: {exc}") from exc
    _strip_docstrings(lean_mod)
    assert len(lean_mod.body) == 1 and isinstance(lean_mod.body[0], ast.FunctionDef), (
        "interNodeProgram quotation must define one top-level function"
    )
    lean_fn = lean_mod.body[0]

    py_mod = ast.parse(py_text)
    py_fns = [
        n for n in py_mod.body
        if isinstance(n, ast.FunctionDef) and n.name == "all_to_all_vdev_2d_offset_inter_node"
    ]
    assert len(py_fns) == 1, "expected one top-level all_to_all_vdev_2d_offset_inter_node in Python source"
    py_fn = py_fns[0]
    _strip_docstrings(py_fn)

    assert ast.dump(py_fn, include_attributes=False) == ast.dump(lean_fn, include_attributes=False), (
        "AST mismatch between all_to_all_vdev_2d_offset_inter_node.py and Kernels.lean::interNodeProgram"
    )


def run(
    py_text: str,
    kernels_text: str,
    model_text: str,
    corr_text: str,
    neg_text: str,
    check_text: str,
    report_text: str,
) -> None:
    check_census(py_text)
    check_ast_semantics(py_text)
    check_python_ref_and_fixture(neg_text)
    check_quotation_correspondence(py_text, kernels_text)
    check_lean_anchors(kernels_text, model_text, corr_text, neg_text, check_text, report_text)


def self_test(
    py_text: str,
    kernels_text: str,
    model_text: str,
    corr_text: str,
    neg_text: str,
    check_text: str,
    report_text: str,
) -> None:
    mutations = [
        (
            "downgrade meta_flags release scope sys->gpu",
            py_text.replace(
                'T.st(ts_meta_flags[rank], 1, scope="sys", sem="release", dst_pe=d)',
                'T.st(ts_meta_flags[rank], 1, scope="gpu", sem="release", dst_pe=d)',
                1,
            ),
            kernels_text, model_text, corr_text, neg_text, check_text, report_text,
        ),
        (
            "downgrade fwd_flags wait semantics acquire->volatile",
            py_text.replace(
                'T.wait_eq(ts_fwd_flags[pid], 1, scope="sys", semantics="acquire")',
                'T.wait_eq(ts_fwd_flags[pid], 1, scope="sys", semantics="volatile")',
                1,
            ),
            kernels_text, model_text, corr_text, neg_text, check_text, report_text,
        ),
        (
            "reintroduce forbidden T.barrier_blocks (E-TS19)",
            py_text.replace(
                'T.wait_eq(ts_grid_flags[2 + (1 - pid)], 1, scope="gpu", semantics="acquire")',
                'T.barrier_blocks()',
                1,
            ),
            kernels_text, model_text, corr_text, neg_text, check_text, report_text,
        ),
        (
            "enable TL_ENABLE_FAST_MATH=True on main kernel",
            py_text.replace(
                "TL_ENABLE_FAST_MATH: False",
                "TL_ENABLE_FAST_MATH: True",
                1,
            ),
            kernels_text, model_text, corr_text, neg_text, check_text, report_text,
        ),
        (
            "drop not HAS_INPUT_OFF Phase 1 scan guard",
            py_text.replace(
                "if not HAS_INPUT_OFF:",
                "if HAS_INPUT_OFF:",
                1,
            ),
            kernels_text, model_text, corr_text, neg_text, check_text, report_text,
        ),
        (
            "corrupt fixtureParams row 0 in Negative.lean",
            py_text,
            kernels_text, model_text, corr_text,
            neg_text.replace("| 0, 0 => 1 | 0, 1 => 0 | 0, 2 => 1 | 0, 3 => 1", "| 0, 0 => 0 | 0, 1 => 0 | 0, 2 => 1 | 0, 3 => 1", 1),
            check_text, report_text,
        ),
        (
            "introduce open private in Check.lean",
            py_text,
            kernels_text, model_text, corr_text, neg_text,
            "open private foo from Bar\n" + check_text,
            report_text,
        ),
        (
            "mutate tgt_relay expression inside Kernels.lean quotation",
            py_text,
            kernels_text.replace(
                "tgt_relay = tn * LOCAL_WORLD_SIZE + local_rank;",
                "tgt_relay = tn * LOCAL_WORLD_SIZE;",
                1,
            ),
            model_text, corr_text, neg_text, check_text, report_text,
        ),
        (
            "delete A14 boundary notice from REPORT.md",
            py_text,
            kernels_text, model_text, corr_text, neg_text, check_text,
            report_text.replace("A14", "REDACTED"),
        ),
    ]
    for label, *args in mutations:
        rejected = False
        try:
            run(*args)
        except AssertionError:
            rejected = True
        assert rejected, f"self-test mutation was NOT rejected: {label}"
    print(f"check_sources.py --self-test: all {len(mutations)} mutations rejected")


def main() -> None:
    texts = (
        PY_SRC.read_text(),
        KERNELS_LEAN.read_text(),
        MODEL_LEAN.read_text(),
        CORRECTNESS_LEAN.read_text(),
        NEGATIVE_LEAN.read_text(),
        CHECK_LEAN.read_text(),
        REPORT_MD.read_text(),
    )
    run(*texts)
    if "--self-test" in sys.argv:
        self_test(*texts)
    print("check_sources.py: all checks passed")


if __name__ == "__main__":
    main()
