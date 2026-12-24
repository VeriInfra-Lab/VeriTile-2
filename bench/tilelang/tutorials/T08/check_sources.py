#!/usr/bin/env python3
"""Check the project-written (项目自写) TileScale K20 and K21 sources (#2587, owner list 79 item 3c).

For each source: the SHA-256 pin, the TileScale 71e71457 conventions, the statements that carry the
algorithm against the Triton-distributed kernel they mirror (after the documented renaming), and the
pure-Python reference with a control. `--self-test` also shows that single-statement mutations of
each source are rejected. There is no Lean quotation; nothing here is a proof.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
UPSTREAM_RS = ROOT / "bench/dist/tutorials/T08/reduce_scatter_mesh_fixed.py"
FORBIDDEN = ("nvshmem", "libshmem", "barrier_blocks", "sync_blocks", "nc=True", "sizeof")


def extract_function(module: ast.Module, name: str) -> ast.FunctionDef:
    found = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(found) != 1:
        raise ValueError(f"expected one top-level function {name!r}, found {len(found)}")
    return found[0]


class _Rename(ast.NodeTransformer):
    def __init__(self, names: dict[str, str]):
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(self.names.get(node.id, node.id), node.ctx), node)


def statements(fn: ast.FunctionDef, rename: dict[str, str] | None = None) -> set[str]:
    """Unparsed simple statements, `for` headers and `if` tests anywhere in `fn`."""
    tree = _Rename(rename or {}).visit(ast.parse(ast.unparse(fn)))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.Expr, ast.AnnAssign)):
            out.add(ast.unparse(node))
        elif isinstance(node, ast.For):
            out.add(f"for {ast.unparse(node.target)} in {ast.unparse(node.iter)}")
        elif isinstance(node, ast.If):
            out.add(f"if {ast.unparse(node.test)}")
    return out


def require_all(have: set[str], needed: tuple[str, ...], where: str) -> None:
    missing = [s for s in needed if s not in have]
    if missing:
        raise ValueError(f"{where}: missing statement(s): " + "; ".join(missing))


def check_conventions(fn: ast.FunctionDef, name: str) -> None:
    code = ast.unparse(fn)
    for token in FORBIDDEN:
        if token in code:
            raise ValueError(f"{name}: forbidden token {token!r} in TileScale kernel")


def load_module(path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Each spec: port file, pinned digest, port function, upstream function, renaming of upstream
# names to port names, statements both sides must contain after renaming, and port-only statements.
SPECS = {
    "K20": dict(
        source=HERE / "k20_inter_node_p2p.py",
        sha256="c4a4611b10ef7a523c9d3fb0f46e34f2526f4c36f5a25414f953d8277f3bbb9b",
        function="inter_node_p2p_for_same_local_rank_kernel",
        upstream=(UPSTREAM_RS, "kernel_inter_node_p2p_for_same_local_rank"),
        rename={"world_size": "WORLD_SIZE", "local_world_size": "LOCAL_WORLD_SIZE", "nnodes": "NNODES",
                "offset": "OFFSET", "M_per_rank": "M_PER_RANK"},
        shared=(
            "NNODES = WORLD_SIZE // LOCAL_WORLD_SIZE",
            "node_id = rank // LOCAL_WORLD_SIZE",
            "local_rank = rank % LOCAL_WORLD_SIZE",
            "remote_node_id = (OFFSET + 1 + node_id) % NNODES",
            "remote_rank = local_rank + remote_node_id * LOCAL_WORLD_SIZE",
        ),
        port_only=(
            "rank = T.get_rank()",
            "T.put_block(T.address_of(rs_per_node_buf[remote_node_id * M_PER_RANK, 0]), "
            "T.address_of(p2p_buf[node_id * M_PER_RANK, 0]), M_PER_RANK * N, dst_pe=remote_rank)",
        ),
        upstream_only=(
            "libshmem_device.putmem_block(output + node_id * nelem_per_rank, "
            "input + remote_node_id * nelem_per_rank, nelem_per_rank * elem_size, remote_rank)",
        ),
    ),
    "K21": dict(
        source=HERE / "k21_add_continuous.py",
        sha256="13741b55529b1aec68b1f145725217be81000c52c5292523e768966059607550",
        function="add_continuous_kernel",
        upstream=(UPSTREAM_RS, "add_continuous_kernel"),
        rename={"num_pid": "NUM_CTAS", "n_blocks": "N_BLOCKS"},
        shared=(),
        port_only=(
            "N_BLOCKS = (N + BLOCK_SIZE - 1) // BLOCK_SIZE",
            "for n in T.serial(pid, N_BLOCKS, NUM_CTAS)",
            "for j in T.serial(tx, BLOCK_SIZE, THREADS)",
            "offs = n * BLOCK_SIZE + j",
            "if offs < N",
            "out[offs] = lhs[offs] + rhs[offs]",
        ),
        upstream_only=(
            "N_BLOCKS = tl.cdiv(N, BLOCK_SIZE)",
            "for n in range(pid, N_BLOCKS, NUM_CTAS)",
            "offs = n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)",
            "mask = offs < N",
            "tl.store(out_ptr + offs, lhs + rhs, mask)",
        ),
    ),
}


def check_source(spec: dict, text: str, check_hash: bool = True) -> None:
    raw = text.encode("utf-8")
    if check_hash and hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"{spec['source'].name}: SHA-256 digest mismatch")
    port = extract_function(ast.parse(text), spec["function"])
    check_conventions(port, spec["function"])
    path, up_name = spec["upstream"]
    upstream = extract_function(ast.parse(path.read_text(encoding="utf-8")), up_name)
    port_stmts = statements(port)
    up_stmts = statements(upstream, spec["rename"])
    require_all(port_stmts, spec["shared"] + spec["port_only"], spec["source"].name)
    require_all(up_stmts, spec["shared"] + spec["upstream_only"], f"{path.name}::{up_name}")


def check_references() -> None:
    k20 = load_module(SPECS["K20"]["source"], "ts_t08_k20")
    rs = [[[100 * r + 10 * row + c for c in range(2)] for row in range(2)] for r in range(2)]
    res = k20.reference_inter_node_p2p(rs, local_world_size=1, offset=0)
    if res["puts"] != [(0, 1), (1, 0)]:
        raise ValueError(f"K20 reference puts {res['puts']}")
    if res["p2p_bufs"][1][0] != rs[0][1] or res["p2p_bufs"][0][1] != rs[1][0]:
        raise ValueError("K20 reference shard placement")
    # Control: OFFSET = 1 turns every put into a self-put, so no shard crosses ranks.
    ctrl = k20.reference_inter_node_p2p(rs, local_world_size=1, offset=1)
    if ctrl["puts"] != [(0, 0), (1, 1)] or ctrl["p2p_bufs"] == res["p2p_bufs"]:
        raise ValueError("K20 control must self-put and differ from the positive reference")
    # Four ranks on two nodes: each rank sends to the same local rank on the other node.
    four = k20.reference_inter_node_p2p([[[r, 0], [r, 1]] for r in range(4)], local_world_size=2)
    if four["puts"] != [(0, 2), (1, 3), (2, 0), (3, 1)]:
        raise ValueError(f"K20 two-node reference puts {four['puts']}")

    k21 = load_module(SPECS["K21"]["source"], "ts_t08_k21")
    one, two = k21.round_bf16_bits(1.0), k21.round_bf16_bits(2.0)
    out = k21.reference_add_continuous([one] * 10, [two] * 10, block_size=4, num_ctas=2)
    if out != [k21.round_bf16_bits(3.0)] * 10:
        raise ValueError("K21 reference sum")
    if k21.round_bf16_bits(1.0 + 2 ** -8) != one or k21.round_bf16_bits(1.0 + 3 * 2 ** -9) != one + 1:
        raise ValueError("K21 BF16 rounding is not nearest-even")
    if k21.reference_add_continuous([one] * 10, [two] * 10, block_size=4, num_ctas=1) != out:
        raise ValueError("K21 one CTA must still cover every block through the stride loop")
    # Control: a zero right operand (the GPU batch's control launch) must change the result.
    if k21.reference_add_continuous([one] * 10, [0] * 10, block_size=4, num_ctas=2) == out:
        raise ValueError("K21 zero-rhs control must differ from the positive reference")
    tail = k21.reference_add_continuous([one] * 9, [two] * 9, block_size=4, num_ctas=3)
    if None in tail or len(tail) != 9:
        raise ValueError("K21 mask must write exactly the first N elements")


def _mutate_once(text: str, old: str, new: str, function: str) -> str:
    """Replace the first `old` inside `function` (the docstring quotes some of the same text)."""
    head, sep, body = text.partition(f"def {function}(")
    if not sep or old not in body:
        raise ValueError(f"mutation target {old!r} not found in {function}")
    return head + sep + body.replace(old, new, 1)


MUTATIONS = {
    "K20": (
        ("remote node offset dropped", "(OFFSET + 1 + node_id)", "(OFFSET + node_id)"),
        ("put to self", "dst_pe=remote_rank", "dst_pe=rank"),
        ("source and destination rows swapped", "rs_per_node_buf[remote_node_id * M_PER_RANK, 0]",
         "rs_per_node_buf[node_id * M_PER_RANK, 0]"),
        ("byte count instead of elements", "M_PER_RANK * N,", "M_PER_RANK * N * 2,"),
        ("forbidden barrier", "rank = T.get_rank()", "rank = T.get_rank()\n            T.barrier_blocks(p2p_buf)"),
    ),
    "K21": (
        ("grid stride dropped", "T.serial(pid, N_BLOCKS, NUM_CTAS)", "T.serial(pid, N_BLOCKS, N_BLOCKS)"),
        ("mask dropped", "if offs < N:", "if offs < N + 1:"),
        ("operand dropped", "out[offs] = lhs[offs] + rhs[offs]", "out[offs] = lhs[offs]"),
        ("ceil division to floor", "(N + BLOCK_SIZE - 1) // BLOCK_SIZE", "N // BLOCK_SIZE"),
    ),
}


def self_test(specs: dict, mutations: dict) -> int:
    total = 0
    for key, spec in specs.items():
        text = spec["source"].read_text(encoding="utf-8")
        cases = [("sha256 pin mismatch", text + "\n# changed\n", True)]
        cases += [(label, _mutate_once(text, old, new, spec["function"]), False) for label, old, new in mutations[key]]
        for label, mutated, chk_hash in cases:
            try:
                check_source(spec, mutated, check_hash=chk_hash)
            except ValueError:
                total += 1
                continue
            raise SystemExit(f"self-test [{key}: {label}] unexpectedly passed")
    return total


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for spec in SPECS.values():
        check_source(spec, spec["source"].read_text(encoding="utf-8"))
    check_references()
    print("TileScale T08 K20/K21 project-written source check passed: SHA-256, conventions, "
          "statements against Triton-distributed RS, and references with controls.")
    if "--self-test" in argv:
        print(f"T08 self-test passed: all {self_test(SPECS, MUTATIONS)} mutations rejected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
