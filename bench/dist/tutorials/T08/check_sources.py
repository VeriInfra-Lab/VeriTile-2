"""Check the pinned T08 source and its K19 publication-loop quotation."""
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import tempfile
import textwrap

HERE = Path(__file__).resolve().parent
PIN = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"
TUTORIAL = "08-overlapping-gemm-reduce-scatter.py"
PRODUCER = "kernel_gemm_rs_producer_persistent"


def statements(source):
    return [ast.dump(stmt) for stmt in ast.parse(textwrap.dedent(source)).body]


def calls(tree, name):
    return sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call) and
                   ast.unparse(n.func) == name), key=lambda n: n.lineno)


def exact(tree, name, expressions):
    actual = [ast.dump(c) for c in calls(tree, name)]
    assert actual == [ast.dump(ast.parse(e, mode="eval").body) for e in expressions], name


def function(tree, name):
    fn, = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == name]
    return fn


def pinned_checkout(checkout, file):
    raw = subprocess.check_output(["git", "-C", checkout, "show", f"{PIN}:{file}"])
    return ast.parse(raw)


def check_sources(source, lean):
    tree = ast.parse(source)
    kernel = function(tree, PRODUCER)
    assert [ast.unparse(d) for d in kernel.decorator_list] == ["triton_dist.jit"]
    body = lean.split("in triton {", 1)[1].split("\n}", 1)[0]
    lines = source.splitlines()
    assert statements(body) == statements("\n".join(lines[262:284])), "publication loop changed"
    exact(kernel, "tl.atomic_add", ['tl.atomic_add(counter_ptr + counter_id, 1, sem="release", scope="gpu")'])
    exact(kernel, "dl.notify", ['dl.notify(barrier_ptr + counter_id, rank, signal=1, comm_scope="gpu")'])
    rank, = calls(kernel, "dl.rank")
    assert lines[rank.lineno - 1].strip() == "rank = dl.rank()"
    host = function(tree, "gemm_rs_multi_node_persistent_op")
    exact(host, "torch.zeros", ["torch.zeros((world_size,), dtype=torch.int32, device=input.device)"])
    producer, = calls(host, "gemm_rs_producer_persistent")
    assert [ast.unparse(arg) for arg in producer.args[3:5]] == ["scatter_signal", "workspace"]
    launch, = calls(function(tree, "gemm_rs_producer_persistent"), f"{PRODUCER}[grid]")
    assert [ast.unparse(arg) for arg in launch.args[6:8]] == ["barrier", "workspace"]
    return kernel


def check_readers(checkout):
    rs = pinned_checkout(checkout, "python/triton_dist/kernels/nvidia/reduce_scatter.py")
    assert ast.unparse(function(rs, "scatter_signal_buf").body[-1].value) == "self.scatter_signal_bufs[self.local_rank]"
    exact(function(rs, "__post_init__"), "self.scatter_signal_buf_list_for_each_node.append", [
        "self.scatter_signal_buf_list_for_each_node.append(self.scatter_signal_bufs[self.local_rank]"
        "[node_id * self.local_world_size:(node_id + 1) * self.local_world_size])"])
    exact(function(rs, "reset_barriers"), "self.signal_bufs[self.local_rank].fill_", [
        "self.signal_bufs[self.local_rank].fill_(0)"])
    exact(rs, "_wait_eq_cuda", ["_wait_eq_cuda(input_flag[segment], 1)",
                                "_wait_eq_cuda(symm_reduce_flags[rank][segment], 1)",
                                "_wait_eq_cuda(scatter_signal_buf_intra_node[remote_local_rank], 1, stream)"])
    ring, = calls(function(rs, "reduce_scatter_for_each_node_ring"), "reduce_scatter_ring_push_1d_intra_node_ce")
    assert ast.unparse(ring.args[3]) == "scatter_signal_buf_intra_node"
    mesh, = calls(function(rs, "reduce_scatter_for_each_node"), "intra_node_scatter")
    assert ast.unparse(mesh.args[2]) == "scatter_signal_buf_intra_node"
    ops = pinned_checkout(checkout, "python/triton_dist/kernels/nvidia/common_ops.py")
    wait, = calls(function(ops, "_wait_eq_cuda"), "cuda.cuStreamWaitValue64")
    assert ast.unparse(wait.args[1]) == "signal_tensor.data_ptr()"


def whole_probe(source, kernel):
    # Python string statements in this JIT are only prose. Keep every computational statement.
    lines = source.splitlines()
    for node in ast.walk(kernel):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            lines[node.lineno-1:node.end_lineno] = [""] * (node.end_lineno-node.lineno+1)
    body = textwrap.dedent("\n".join(lines[kernel.body[0].lineno-1:kernel.end_lineno]))
    header = """import VeriTile.Triton.DSL.PythonTensorTuples
import VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Triton.DSL.CallSignature
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.TensorDescriptor
open scoped VeriTile.Dist.Frontend.TritonDist
def sig : CallSignature where
  pointers := [("a_ptr", .fp16), ("b_ptr", .fp16), ("c_ptr", .fp16), ("barrier_ptr", .i64), ("counter_ptr", .i32)]
  scalars := [("M", .integer), ("N", .integer), ("K", .integer), ("local_world_size", .integer)]
  constexpr := ["BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "EPILOGUE_SUBTILE", "NUM_SMS"]
def probe (a_ptr b_ptr c_ptr barrier_ptr counter_ptr : RegionName)
    (BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K GROUP_SIZE_M NUM_SMS : Nat) (EPILOGUE_SUBTILE : Bool) : Body :=
  with_triton_signature sig in triton {
"""
    with tempfile.TemporaryDirectory() as tmp:
        trial = Path(tmp) / "Whole.lean"
        trial.write_text(header + textwrap.indent(body, "  ") + "\n}\n")
        run = subprocess.run(["lake", "env", "lean", str(trial)], text=True, capture_output=True)
    if run.returncode:
        diagnostic = run.stdout + run.stderr
        assert "<input>:56:22: expected '['" in diagnostic, diagnostic
        print("Full K19 body rejected at the tuple in tl.permute (<input>:56:22).")
    else:
        print("Full K19 body elaborates; update the correspondence report.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="inspect the pinned imported RS and host helpers")
    parser.add_argument("--whole", action="store_true", help="exercise the complete K19 computational body")
    args = parser.parse_args()
    raw = (HERE / TUTORIAL).read_bytes().split(b"\n", 3)[3]
    assert hashlib.sha256(raw).hexdigest() == "a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb"
    source = raw.decode()
    kernel = check_sources(source, (HERE / "Kernels.lean").read_text())
    if args.checkout:
        check_readers(args.checkout)
    if args.whole:
        whole_probe(source, kernel)
    print("Pinned T08 producer, rank bindings and source-to-Lean publication loop match.")


if __name__ == "__main__":
    main()
