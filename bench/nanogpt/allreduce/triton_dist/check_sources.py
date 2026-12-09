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

# The one-shot push reduction: in = symmetric buffer, begin_idx = rank, NUM_SPLITS = world_size.
ONE_SHOT_REDUCE = ("kernel_ring_reduce_non_tma(symm_buffer_ptr, output_ptr, n_elements, rank, "
                   "world_size, BLOCK_SIZE=BLOCK_SIZE)")
# Ring order of the helper, transcribed as `ringSegment`/`ringOrder` in Contract.lean.
RING_ORDER = [
    "segment = (begin_idx + 1) % NUM_SPLITS",
    "for i in range(1, NUM_SPLITS):",
    "segment = (i + begin_idx + 1) % NUM_SPLITS",
    "accum += data",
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


def check_ring(text):
    helper = next(f for f in ast.parse(text).body
                  if isinstance(f, ast.FunctionDef) and f.name == "kernel_ring_reduce_non_tma")
    assert [a.arg for a in helper.args.args][:5] == [
        "in_ptr", "out_ptr", "elems_per_rank", "begin_idx", "NUM_SPLITS"], "helper parameters"
    lines = [line.strip() for line in ast.unparse(helper).splitlines()]
    at = 0
    for wanted in RING_ORDER:
        assert wanted in lines[at:], f"ring order: missing {wanted!r}"
        at = lines.index(wanted, at) + 1


def check_dispatch(tree):
    fn = next(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "all_reduce")
    table = next(n for n in ast.walk(fn) if isinstance(n, ast.Dict))
    found = {ast.unparse(k).removeprefix("AllReduceMethod."): ast.unparse(v)
             for k, v in zip(table.keys, table.values)}
    assert found == DISPATCH, f"dispatch table {found}"


def run(text, ring):
    tree = ast.parse(pinned_body(text))
    roots = check_roots(tree)
    check_one_shot(roots)
    check_dispatch(tree)
    check_ring(ring)


def self_test(text, ring):
    mutations = [
        ("digest", text.replace("barrier_on_this_grid(grid_barrier_ptr, use_cooperative)\n\n    # all-gather",
                                "barrier_on_this_grid(grid_barrier_ptr, use_cooperative)\n    # all-gather", 1), ring),
        ("begin_idx", None, None),
        ("ring step", text, ring.replace("segment = (i + begin_idx + 1) % NUM_SPLITS",
                                         "segment = (i + begin_idx) % NUM_SPLITS", 1)),
        ("ring bound", text, ring.replace("for i in range(1, NUM_SPLITS):",
                                          "for i in range(1, NUM_SPLITS - 1):", 1)),
    ]
    for label, mutated, mring in mutations:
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
        assert mutated != text or mring != ring, f"self-test {label}: mutation did not apply"
        try:
            run(mutated, mring)
        except AssertionError:
            print(f"self-test {label}: rejected")
            continue
        raise SystemExit(f"self-test {label}: accepted")


def main():
    text = SOURCE.read_text()
    ring = RING.read_text()
    run(text, ring)
    print(f"allreduce.py: pin ok, {len(ROOTS)} JIT roots, "
          f"{sum(len(s) for _, s in ROOTS.values())} synchronization sites, dispatch table ok")
    print("one-shot push reduces with begin_idx = rank, NUM_SPLITS = world_size; ring order ok")
    if "--self-test" in sys.argv:
        self_test(text, ring)


if __name__ == "__main__":
    main()
