"""Compare the importable K19 producer with the pinned JIT, host buffers and launch.

Accepts the upstream tutorial at 7908e4ea or its attributed copy. Both the
full-width host epilogue and the half-width specialization are checked by Lean.
"""
import argparse
import ast
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.bench.jit_correspondence import check as check_jit

SOURCE_SHA = "a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb"
COPY_SHA = "af627854762a23bc2e6e07dc88d5370efc45c5c905d5c50d63f500f8ffc2b896"
NAME = "kernel_gemm_rs_producer_persistent"
K19 = ROOT / "bench/dist/tutorials/T08/K19.lean"


def function(tree, name):
    result, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    return result


def assigned(node, name):
    result, = (s.value for s in node.body if isinstance(s, ast.Assign)
               and any(ast.unparse(t) == name for t in s.targets))
    return result


def call(tree, name):
    result, = (n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == name)
    return result


def keyword(node, name):
    value, = (k.value for k in node.keywords if k.arg == name)
    return ast.unparse(value)


def checked(source, lean):
    tree = ast.parse(source)
    main, = (s for s in tree.body if isinstance(s, ast.If)
             and ast.unparse(s.test) == "__name__ == '__main__'")
    assert ast.unparse(assigned(main, "input_dtype")) == "torch.bfloat16", "input storage"
    assert ast.unparse(assigned(main, "output_dtype")) == "input_dtype", "output storage"
    data = function(main, "_make_data")
    assert [ast.unparse(x.elts[1]) for x in assigned(data, "data_config").elts] == [
        "input_dtype", "input_dtype"], "A and B generator storage"
    assert ast.unparse(assigned(data, "generator")) == "generate_data(data_config)"
    assert ast.unparse(assigned(data, "(input, weight)")) == "next(generator)"
    assert ast.unparse(assigned(main, "(input, weight)")) == "_make_data(M)"
    benchmarks = [c for c in ast.walk(main) if isinstance(c, ast.Call)
                  and ast.unparse(c.func) == "partial" and ast.unparse(c.args[0]) == "gemm_rs_multi_node"]
    runner, = benchmarks
    assert [ast.unparse(x) for x in runner.args[1:]] == ["input", "weight", "dist_gemm_rs_ctx"]
    context = function(tree, "create_gemm_rs_context")
    assert ast.unparse(call(main, "create_gemm_rs_context").args[5]) == "output_dtype"
    buffers = assigned(context, "gemm_out_bufs")
    assert ast.unparse(buffers.func) == "nvshmem_create_tensors" and keyword(buffers, "dtype") == "output_dtype"
    assert keyword(assigned(context, "ctx"), "symm_gemm_out_bufs") == "gemm_out_bufs"
    getter = function(tree, "get_gemm_out_buf")
    assert ast.unparse(getter.body[-1]) == "return self.symm_gemm_out_bufs[local_rank][:M]"
    entry = function(tree, "gemm_rs_multi_node")
    assert ast.unparse(assigned(entry, "c")) == "gemm_rs_multi_node_persistent_op(a, b, ctx)"
    host = function(tree, "gemm_rs_multi_node_persistent_op")
    assert ast.unparse(assigned(host, "input")) == "padded_to_BLOCK_M(input, world_size, ctx.BLOCK_M)"
    assert keyword(call(function(tree, "padded_to_BLOCK_M"), "torch.empty"), "dtype") == "input.dtype"
    assert ast.unparse(assigned(host, "gemm_out")) == "ctx.get_gemm_out_buf(input)"
    assert ast.unparse(assigned(host, "scatter_signal")) == "ctx.rs_ctx.scatter_signal_buf"
    assert keyword(assigned(host, "workspace"), "dtype") == "torch.int32"
    wrapper = call(host, "gemm_rs_producer_persistent")
    assert [ast.unparse(value) for value in wrapper.args] == [
        "input", "weight", "gemm_out", "scatter_signal", "workspace", "world_size", "local_world_size", "num_gemm_sms"]
    launch = call(function(tree, "gemm_rs_producer_persistent"), f"{NAME}[grid]")
    positional = [
        ("a_ptr", "a"), ("b_ptr", "b"), ("c_ptr", "c"), ("M", "M"), ("N", "N"), ("K", "local_K"),
        ("barrier_ptr", "barrier"), ("counter_ptr", "workspace"), ("local_world_size", "local_world_size"),
        ("BLOCK_SIZE_M", "BLOCK_SIZE_M"), ("BLOCK_SIZE_N", "BLOCK_SIZE_N"), ("BLOCK_SIZE_K", "BLOCK_SIZE_K"),
        ("GROUP_SIZE_M", "GROUP_SIZE_M"), ("EPILOGUE_SUBTILE", "False")]
    args = function(tree, NAME).args.args
    assert [x.arg for x in args] == [name for name, _ in positional] + ["NUM_SMS"], "JIT argument order"
    assert [ast.unparse(x) for x in launch.args] == [value for _, value in positional], "launch argument order"
    assert keyword(launch, "NUM_SMS") == "num_gemm_sms", "persistent launch budget"
    signature = {
        "pointers": [["a_ptr", "bf16"], ["b_ptr", "bf16"], ["c_ptr", "bf16"],
                     ["barrier_ptr", "i64"], ["counter_ptr", "i32"]],
        "scalars": [[s, "integer"] for s in ("M", "N", "K", "local_world_size")],
        "constexpr": [name for name, _ in positional[9:]] + ["NUM_SMS"],
    }
    return check_jit(source, lean, NAME, "producer", "producerSignature", signature)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    try:
        raw = args.source.read_bytes()
        if hashlib.sha256(raw).hexdigest() == COPY_SHA:
            raw = raw.split(b"\n", 3)[3]
        if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
            raise ValueError("K19 source differs from Triton-distributed 7908e4ea")
        result = checked(raw.decode(), K19.read_text())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"K19: {result['statements']} pinned statements, 15 ordered host arguments and BF16 A/B/C.", flush=True)
    return subprocess.run(["lake", "env", "lean", str(K19)], cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
