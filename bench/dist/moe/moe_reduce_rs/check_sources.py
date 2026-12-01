"""Check all D4 JIT sources, synchronization slices and the stale-flag repair."""
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import tempfile
import textwrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FILE = "moe_reduce_rs.py"
SLICES = {"nonPersistentPublish": (240, 246), "persistentPublish": (322, 327),
          "a2aReady": (583, 586), "a2aGridBarrier": (617, 617), "ringReady": (664, 667),
          "ringReceive": (685, 688), "ringPublish": (721, 727)}
SYNC = {"atomic_add", "st", "__syncthreads", "dl.wait", "dl.consume_token", "libshmem_device.signal_wait_until",
        "libshmem_device.signal_op", "barrier_on_this_grid", "barrier_all_intra_node_atomic_cas_block"}
EXPECTED = {
    "swizzle_2d_by_group_n": (),
    "moe_gather_rs_grouped_gemm_kernel": (241,243,245),
    "moe_gather_rs_grouped_gemm_persistent_kernel": (322,324,326),
    "moe_grouped_gemm_kernel": (), "moe_grouped_gemm_persistent_kernel": (),
    "reduce_topk_reduce_scatter_a2a_intra_node_kernel": (583,585,586,617,619),
    "reduce_topk_reduce_scatter_ring_intra_node_kernel": (667,670,671,686,688,721,723,725,727),
}


def nodes(text):
    return [ast.dump(x) for x in ast.parse(textwrap.dedent(text)).body]


def parse_roots(source):
    return {f.name:f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and any(
        ast.unparse(d.func if isinstance(d, ast.Call) else d) in {"triton.jit", "triton_dist.jit"}
        for d in f.decorator_list)}


def check_host(original, fixed):
    # Require an exact whole-module AST match after moving the one reset. This
    # preserves the launch functions, all seven JIT bodies and every signature.
    tree = ast.parse(original)
    host, = [f for f in tree.body if getattr(f, "name", "") == "run_moe_reduce_rs"]
    def position(call):
        ix, = [i for i, stmt in enumerate(host.body) if isinstance(stmt, ast.Expr) and
               isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func) == call]
        return ix
    wait = position("ctx.reduce_stream.wait_stream")
    reset = position("ctx.gemm_done_flag.zero_")
    assert wait < reset < position("moe_gather_rs_grouped_gemm")
    assert any(isinstance(x, ast.With) and "reduce_topk_reduce_scatter_intra_node" in ast.unparse(x)
               for x in host.body[reset+1:])
    host.body.insert(wait, host.body.pop(reset))
    assert ast.dump(tree) == ast.dump(ast.parse(fixed)), "fixed program must move just the per-invocation reset"
    assert position("ctx.gemm_done_flag.zero_") < position("ctx.reduce_stream.wait_stream")


def check(source, fixed, lean):
    kernels = parse_roots(source)
    assert kernels.keys() == EXPECTED.keys()
    for name, f in kernels.items():
        seen = sorted(n.lineno for n in ast.walk(f) if isinstance(n, ast.Call) and ast.unparse(n.func) in SYNC)
        assert tuple(seen) == EXPECTED[name], (name, seen)
    lines = source.splitlines()
    for name, (start, stop) in SLICES.items():
        body = lean.split(f"def {name} ", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
        assert nodes(body) == nodes("\n".join(lines[start-1:stop])), name
    helper = (ROOT / "VeriTile/Dist/Frontend/TritonExt/SourceHelpers.lean").read_text()
    body = helper.split("def swizzleN :",1)[1].split("constexpr_args [GROUP_SIZE_N] {",1)[1].split("\n}",1)[0]
    assert nodes(body) == [ast.dump(x) for x in kernels["swizzle_2d_by_group_n"].body[1:]]
    check_host(source, fixed)
    return kernels

def probe_whole(kernel, source):
    """Compile the actual computational body, including helper calls and early returns."""
    original = source.splitlines()
    for node in ast.walk(kernel):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            original[node.lineno-1:node.end_lineno] = [""] * (node.end_lineno-node.lineno+1)
    body = textwrap.dedent("\n".join(original[kernel.body[0].lineno-1:kernel.end_lineno]))
    consts = [a.arg for a in kernel.args.args if a.annotation]
    pointers = [a.arg for a in kernel.args.args if a.arg.endswith("_ptr")]
    scalars = [a.arg for a in kernel.args.args if a.arg not in consts + pointers]
    ints = {"gather_index_ptr", "expert_index_ptr", "M_ptr", "counter_ptr", "barrier_ptr", "grid_barrier_ptr",
            "gemm_done_flag_ptr", "gemm_done_signal_ptr", "rs_counter_ptr", "counter_ptr"}
    def dtype(p):
        return "i64" if p in ("symm_barrier_ptr", "symm_signal_ptr") else "i32" if p in ints else "fp16"
    def pairs(names, get_type):
        return "[" + ", ".join(f'("{n}", .{get_type(n)})' for n in names) + "]"
    nat = [c for c in consts if c != "use_cooperative"]
    groups = [(pointers, "RegionName"), (nat, "Nat")] + [([c], "Bool") for c in consts if c == "use_cooperative"]
    bindings = " ".join(f"({' '.join(names)} : {kind})" for names, kind in groups if names)
    header = """import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Triton.DSL.PythonTensorTuples
import VeriTile.Triton.DSL.CallSignature
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open scoped VeriTile.Dist.Frontend.TritonDist
def sig : CallSignature where
"""
    header += f"  pointers := {pairs(pointers, dtype)}\n  scalars := {pairs(scalars, lambda _: 'integer')}\n"
    header += "  constexpr := [" + ", ".join(f'"{c}"' for c in consts) + "]\n"
    header += f"def kernel {bindings} : Body := with_local_jit_helpers in with_triton_signature sig in triton {{\n"
    with tempfile.TemporaryDirectory() as tmp:
        trial = Path(tmp) / "Complete.lean"
        trial.write_text(header + textwrap.indent(body, "  ") + "\n}\n")
        run = subprocess.run(["lake", "env", "lean", str(trial)], text=True, capture_output=True)
    if run.returncode == 0:
        return "accepted"
    out = run.stdout + run.stderr
    if "error:" not in out:
        raise RuntimeError(out)
    return out.split("error: ", 1)[1].splitlines()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whole", action="store_true", help="also compile all six complete kernel quotations")
    args = parser.parse_args()
    raw = (HERE / FILE).read_bytes().split(b"\n", 3)[3]
    assert hashlib.sha256(raw).hexdigest() == "85002be7b57a4f26bc0910599621902f9e9c5b9782e63588474e1092be7214a1"
    source = raw.decode()
    fixed = (HERE / "moe_reduce_rs_fixed.py").read_text().split("\n", 3)[3]
    kernels = check(source, fixed, (HERE / "Kernels.lean").read_text())
    print("7 roots, 20 synchronization/token sites, 7 publication/consumer quotations and the complete helper match.")
    if args.whole:
        for name, fn in kernels.items():
            if name != "swizzle_2d_by_group_n":
                print(name, probe_whole(fn, source), flush=True)


if __name__ == "__main__":
    main()
