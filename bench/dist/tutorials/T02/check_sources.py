"""Check the full T02 quotations and the two host changes without importing Triton."""
import ast
import hashlib
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "nvshmem_device_producer_all_gather_2d_put_block_kernel"
PIN = "803f0cbbefe90d695b808cc88802fe0f807663e6e64125b87cf25eb761a72757"


def body(tree):
    kernels = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
               and any(ast.unparse(dec) in {"triton_dist.jit", "triton.jit"}
                       for dec in node.decorator_list)]
    assert [node.name for node in kernels] == [NAME], "expected exactly the distributed JIT"
    return kernels[0]


def verify_signatures(lean):
    sys.path.insert(0, str(HERE.parents[3]))
    from scripts.bench.jit_correspondence import check

    contract = {
        "pointers": [["remote_tensor_ptr", "fp16"], ["signal_buffer_ptr", "i64"]],
        "scalars": [[name, "integer"] for name in
                    ("elem_per_rank", "size_per_elem", "signal_target", "local_rank", "world_size")],
        "constexpr": ["DISPATCH_BLOCK_NUM"],
    }
    for filename in ("02-intra-node-allgather.py", "02-intra-node-allgather-fixed.py"):
        result = check((HERE / filename).read_text(), lean, NAME, NAME, "signature", contract)
        print(f"{filename}: {result['status']}, {result['statements']} statements")


def compare():
    original = (HERE / "02-intra-node-allgather.py").read_bytes()
    assert hashlib.sha256(original.split(b"\n", 3)[3]).hexdigest() == PIN, "original pin"
    original = ast.parse(original)
    fixed = ast.parse((HERE / "02-intra-node-allgather-fixed.py").read_text())
    lean = (HERE / "Kernels.lean").read_text()
    assert lean.count(f"def {NAME}") == 1 and lean.count("in triton {") == 1
    verify_signatures(lean)
    quotation = lean.split("in triton {", 1)[1].split("\n}", 1)[0]
    parsed = ast.parse(textwrap.dedent(quotation))
    for tree in [original, fixed]:
        fn = body(tree)
        assert [ast.dump(s) for s in fn.body] == [ast.dump(s) for s in parsed.body], "quotation differs"
        assert [arg.arg for arg in fn.args.args] == [
            "remote_tensor_ptr", "signal_buffer_ptr", "elem_per_rank", "size_per_elem",
            "signal_target", "local_rank", "world_size", "DISPATCH_BLOCK_NUM"]
        assert ast.unparse(fn.args.args[-1].annotation) == "tl.constexpr"
    main = original.body[-1].body
    barriers = [i for i, s in enumerate(main)
                if ast.unparse(s) == "nvshmem_barrier_all_on_stream(torch.cuda.current_stream())"]
    assert len(barriers) == 3
    main.insert(barriers[1], ast.parse("symm_signal[rank].fill_(1)").body[0])
    calls = [n for n in ast.walk(original) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == f"{NAME}[grid]"]
    assert len(calls) == 1 and ast.unparse(calls[0].args[-1]) == "num_ranks"
    calls[0].args[-1] = ast.parse("num_ranks - 1", mode="eval").body
    assert ast.dump(original) == ast.dump(fixed), "unexpected fixed host or kernel change"
    peer = body(fixed).body[1].body[0].value
    assert ast.unparse(peer) == "(local_rank + pid + 1) % world_size"
    for n in (1, 2, 3, 4, 8):
        for rank in range(n):
            peers = [(rank + p + 1) % n for p in range(n)]
            assert peers[-1] == rank and sorted(peers[:-1]) == [r for r in range(n) if r != rank]
    print("T02: pinned original, 2/2 complete JIT bodies, exact host delta, 18 sender schedules")


if __name__ == "__main__":
    compare()
