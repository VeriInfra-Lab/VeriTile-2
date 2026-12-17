"""Check the pinned Triton-distributed allreduce.py and the ring order transcribed in Contract.lean.

No Triton import and no network: the checks read the vendored copy and the T06 copy of
`kernel_ring_reduce_non_tma`. `--self-test` mutates each checked fact and requires a failure.
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = HERE / "allreduce.py"
REPAIRED = HERE / "allreduce_repaired.py"
RING = ROOT / "bench/dist/tutorials/T06/reduce_scatter_final.py"
PIN = "8e1c869d83acdbcdbd2ed75bbe091105e9e955a9dd8271e87789eae614c45b56"
HEADER_LINES = 3

# JIT root -> (first, last) line of the def in the pin, and its synchronization sites.
ROOTS = {
    "allreduce_double_tree_intra_node_kernel": ((216, 330), [
        (248, "remote_ptr"), (253, "remote_ptr"), (258, "remote_ptr"),
        (267, "signal_wait_until"), (269, "__syncthreads"), (272, "signal_wait_until"),
        (274, "__syncthreads"), (295, "__syncthreads"), (297, "signal_op"),
        (303, "signal_wait_until"), (305, "__syncthreads"), (322, "__syncthreads"),
        (324, "signal_op"), (327, "__syncthreads"), (329, "signal_op")]),
    "allreduce_one_shot_push_intra_node_kernel": ((334, 384), [
        (357, "barrier_all_block"), (359, "barrier_on_this_grid"), (363, "putmem_signal_block"),
        (374, "signal_wait_until"), (375, "__syncthreads"), (377, "kernel_ring_reduce_non_tma")]),
    "allreduce_one_shot_tma_push_intra_node_kernel": ((388, 444), [
        (415, "barrier_all_block"), (416, "barrier_on_this_grid"), (420, "putmem_signal_nbi_block"),
        (431, "signal_wait_until"), (432, "__syncthreads"), (435, "kernel_ring_reduce_tma")]),
    "allreduce_two_shot_push_intra_node_kernel": ((448, 525), [
        (472, "barrier_all_block"), (473, "barrier_on_this_grid"), (478, "putmem_signal_nbi_block"),
        (489, "signal_wait_until"), (490, "__syncthreads"), (491, "fence"),
        (494, "kernel_ring_reduce_non_tma"), (502, "barrier_on_this_grid"),
        (508, "putmem_signal_nbi_block"), (519, "signal_wait_until"), (520, "__syncthreads"),
        (521, "fence"), (525, "copy_continuous_kernel")]),
    "allreduce_two_shot_multimem_st_intra_node_kernel": ((529, 598), [
        (555, "barrier_all_block"), (556, "barrier_on_this_grid"), (561, "putmem_signal_nbi_block"),
        (572, "signal_wait_until"), (574, "__syncthreads"), (587, "__syncthreads"),
        (590, "remote_mc_ptr"), (593, "multimem_st_b64"), (594, "multimem_st_b64"),
        (596, "barrier_on_this_grid"), (598, "barrier_all_block")]),
    "allreduce_one_shot_multimem_intra_node_kernel": ((603, 657), [
        (634, "barrier_all_intra_node_atomic_cas_block"),
        (636, "barrier_all_intra_node_non_atomic_block"), (639, "barrier_on_this_grid"),
        (641, "remote_mc_ptr"), (646, "multimem_ld_reduce_v4"), (651, "barrier_on_this_grid"),
        (655, "signal_op"), (656, "signal_wait_until"), (657, "__syncthreads")]),
    "allreduce_two_shot_multimem_intra_node_kernel": ((661, 683), [
        (667, "remote_mc_ptr"), (671, "barrier_all_block"), (672, "barrier_on_this_grid"),
        (677, "multimem_ld_reduce_v4"), (678, "multimem_st_b64"), (679, "multimem_st_b64"),
        (681, "barrier_on_this_grid"), (683, "barrier_all_block")]),
}
SYNC = {name for _, sites in ROOTS.values() for _, name in sites}

# The one-shot push reductions: begin_idx = rank, NUM_SPLITS / num_splits = world_size.
ONE_SHOT_REDUCE = ("kernel_ring_reduce_non_tma(symm_buffer_ptr, output_ptr, n_elements, rank, "
                   "world_size, BLOCK_SIZE=BLOCK_SIZE)")
ONE_SHOT_TMA_REDUCE = ("kernel_ring_reduce_tma(symm_recv_ptr, output_ptr, M, N, rank, world_size, "
                       "BLOCK_SIZE_M=BLOCK_SIZE_REDUCE_M, BLOCK_SIZE_N=BLOCK_SIZE_REDUCE_N)")
# Ring order of both helpers, transcribed as `ringSegment`/`ringOrder` in Contract.lean.
RING_ORDER = [
    "segment = (begin_idx + 1) % NUM_SPLITS",
    "for i in range(1, NUM_SPLITS):",
    "segment = (i + begin_idx + 1) % NUM_SPLITS",
    "accum += data",
]
TMA_RING_ORDER = [
    "cur_rank = (begin_idx + 1) % num_splits",
    "for i in range(1, num_splits):",
    "cur_rank = (i + begin_idx + 1) % num_splits",
    "accum += data",
]
# Exact 0-based line indices (inside the pinned body) where Q1(a) inserts `__syncthreads()`.
REPAIRED_INSERTIONS = [
    (372, "    __syncthreads()"),
    (429, "    __syncthreads()"),
]
DISPATCH = {
    "OneShot": "allreduce_one_shot_push_intra_node",
    "TwoShot": "allreduce_two_shot_push_intra_node",
    "OneShot_TMA": "allreduce_one_shot_tma_push_intra_node",
    "OneShot_Multimem": "allreduce_one_shot_multimem_intra_node",
    "DoubleTree": "allreduce_double_tree_intra_node",
    "TwoShot_Multimem": "allreduce_two_shot_multimem_intra_node",
    "TwoShot_Multimem_ST": "allreduce_two_shot_multimem_st_intra_node",
}


def pinned_body(text):
    body = text.split("\n", HEADER_LINES)[HEADER_LINES]
    assert hashlib.sha256(body.encode()).hexdigest() == PIN, "pinned allreduce.py digest"
    return body


def check_roots(tree):
    jit = [f for f in tree.body if isinstance(f, ast.FunctionDef)
           and any("jit" in ast.unparse(d) for d in f.decorator_list)]
    assert [f.name for f in jit] == list(ROOTS), f"JIT roots {[f.name for f in jit]}"
    for f in jit:
        span, expected = ROOTS[f.name]
        assert (f.lineno, f.end_lineno) == span, f"{f.name} spans {(f.lineno, f.end_lineno)}"
        sites = sorted((n.lineno, ast.unparse(n.func).split(".")[-1]) for n in ast.walk(f)
                       if isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[-1] in SYNC)
        assert sites == expected, f"{f.name} sync sites {sites}"
    return {f.name: f for f in jit}


def check_one_shot(roots):
    calls = [ast.unparse(n) for n in ast.walk(roots["allreduce_one_shot_push_intra_node_kernel"])
             if isinstance(n, ast.Call) and ast.unparse(n.func) == "kernel_ring_reduce_non_tma"]
    assert calls == [ONE_SHOT_REDUCE], f"one-shot reduction call {calls}"
    tma_calls = [ast.unparse(n) for n in ast.walk(roots["allreduce_one_shot_tma_push_intra_node_kernel"])
                 if isinstance(n, ast.Call) and ast.unparse(n.func) == "kernel_ring_reduce_tma"]
    assert tma_calls == [ONE_SHOT_TMA_REDUCE], f"one-shot TMA reduction call {tma_calls}"


def check_ring(text):
    parsed = ast.parse(text).body
    helper = next(f for f in parsed
                  if isinstance(f, ast.FunctionDef) and f.name == "kernel_ring_reduce_non_tma")
    assert [a.arg for a in helper.args.args][:5] == [
        "in_ptr", "out_ptr", "elems_per_rank", "begin_idx", "NUM_SPLITS"], "helper parameters"
    lines = [line.strip() for line in ast.unparse(helper).splitlines()]
    at = 0
    for wanted in RING_ORDER:
        assert wanted in lines[at:], f"ring order: missing {wanted!r}"
        at = lines.index(wanted, at) + 1

    tma_helper = next(f for f in parsed
                      if isinstance(f, ast.FunctionDef) and f.name == "kernel_ring_reduce_tma")
    assert [a.arg for a in tma_helper.args.args][:6] == [
        "c_ptr", "out_ptr", "M_per_rank", "N", "begin_idx", "num_splits"], "TMA helper parameters"
    tma_lines = [line.strip() for line in ast.unparse(tma_helper).splitlines()]
    at = 0
    for wanted in TMA_RING_ORDER:
        assert wanted in tma_lines[at:], f"TMA ring order: missing {wanted!r}"
        at = tma_lines.index(wanted, at) + 1


def check_auto_select(tree):
    fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "get_auto_allreduce_method")
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    assert len(body) == 3, f"get_auto_allreduce_method expected 3 statements, got {len(body)}"
    assert isinstance(body[0], ast.If) and ast.unparse(body[0].test) == "is_nvshmem_multimem_supported()"
    assert isinstance(body[1], ast.If) and ast.unparse(body[1].test) == "has_tma() and nbytes < 16 * 1024"
    assert ast.unparse(body[1].body) == "return AllReduceMethod.OneShot_TMA"
    assert ast.unparse(body[2]) == "return AllReduceMethod.OneShot"


def check_repaired(orig_body, rep_text):
    rep_body = rep_text.split("\n", HEADER_LINES)[HEADER_LINES]
    expected_lines = orig_body.splitlines()
    for offset, (idx, line) in enumerate(REPAIRED_INSERTIONS):
        assert expected_lines[idx + offset].startswith("    if thread_idx < world_size:"), (
            f"expected guarded wait at line {idx}, found {expected_lines[idx + offset]!r}")
        expected_lines.insert(idx + offset, line)
    expected = "\n".join(expected_lines) + ("\n" if orig_body.endswith("\n") else "")
    assert rep_body == expected, "allreduce_repaired.py must differ from allreduce.py only by Q1(a) __syncthreads()"


def check_dispatch(tree):
    fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "all_reduce")
    table = next(n for n in ast.walk(fn) if isinstance(n, ast.Dict))
    found = {ast.unparse(k).removeprefix("AllReduceMethod."): ast.unparse(v)
             for k, v in zip(table.keys, table.values)}
    assert found == DISPATCH, f"dispatch table {found}"


def run(text, ring, repaired=None):
    orig_body = pinned_body(text)
    tree = ast.parse(orig_body)
    roots = check_roots(tree)
    check_one_shot(roots)
    check_auto_select(tree)
    check_dispatch(tree)
    check_ring(ring)
    if repaired is not None:
        check_repaired(orig_body, repaired)


def self_test(text, ring, repaired):
    mutations = [
        ("digest", text.replace("barrier_on_this_grid(grid_barrier_ptr, use_cooperative)\n\n    # all-gather",
                                "barrier_on_this_grid(grid_barrier_ptr, use_cooperative)\n    # all-gather", 1), ring, repaired),
        ("begin_idx", None, None, None),
        ("ring step", text, ring.replace("segment = (i + begin_idx + 1) % NUM_SPLITS",
                                         "segment = (i + begin_idx) % NUM_SPLITS", 1), repaired),
        ("ring bound", text, ring.replace("for i in range(1, NUM_SPLITS):",
                                          "for i in range(1, NUM_SPLITS - 1):", 1), repaired),
        ("tma ring step", text, ring.replace("cur_rank = (i + begin_idx + 1) % num_splits",
                                             "cur_rank = (i + begin_idx) % num_splits", 1), repaired),
        ("repaired missing sync", text, ring,
         repaired.replace("    __syncthreads()\n    if thread_idx < world_size:",
                          "    if thread_idx < world_size:", 1)),
    ]
    for label, mutated, mring, mrep in mutations:
        if label == "begin_idx":
            # Bypass the digest to exercise the AST check on its own.
            tree = ast.parse(pinned_body(text).replace(
                "        rank,\n        world_size,\n        BLOCK_SIZE=BLOCK_SIZE,\n    )\n\n\n@triton_dist.jit(do_not_specialize=[\"rank\"])\ndef allreduce_one_shot_tma",
                "        0,\n        world_size,\n        BLOCK_SIZE=BLOCK_SIZE,\n    )\n\n\n@triton_dist.jit(do_not_specialize=[\"rank\"])\ndef allreduce_one_shot_tma", 1))
            try:
                check_one_shot(check_roots(tree))
            except AssertionError:
                print(f"self-test {label}: rejected")
                continue
            raise SystemExit(f"self-test {label}: accepted")
        assert mutated != text or mring != ring or mrep != repaired, f"self-test {label}: mutation did not apply"
        try:
            run(mutated, mring, mrep)
        except AssertionError:
            print(f"self-test {label}: rejected")
            continue
        raise SystemExit(f"self-test {label}: accepted")


def main():
    text = SOURCE.read_text()
    repaired = REPAIRED.read_text()
    ring = RING.read_text()
    run(text, ring, repaired)
    print(f"allreduce.py: pin ok, {len(ROOTS)} JIT roots, "
          f"{sum(len(s) for _, s in ROOTS.values())} synchronization sites, dispatch table ok")
    print("allreduce_repaired.py: exact Q1(a) diff (+2 __syncthreads() in OneShot and OneShot_TMA) ok")
    print("one-shot push and one-shot TMA push reduce with begin_idx = rank, world_size; ring orders ok; auto-select ok")
    if "--self-test" in sys.argv:
        self_test(text, ring, repaired)


if __name__ == "__main__":
    main()
