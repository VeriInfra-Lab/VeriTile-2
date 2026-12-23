"""Check the pinned T08 source, its K19 publication-loop quotation, K20, K21 add_continuous_kernel, and the repaired device ring source."""
import argparse
import ast
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import textwrap

HERE = Path(__file__).resolve().parent
PIN = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"
TUTORIAL = "08-overlapping-gemm-reduce-scatter.py"
PRODUCER = "kernel_gemm_rs_producer_persistent"
REPAIRED_RING_PY = "ring_reduce_scatter_repaired.py"
REPAIRED_RING_LEAN = "K21RepairedRing.lean"
REPAIRED_RING_KERNEL = "ring_reduce_scatter_fused_kernel"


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
    check_k21_ast(rs)


def pinned_reduce_scatter():
    return ast.parse(pinned_reduce_scatter_text())


def pinned_reduce_scatter_text():
    """Recover the exact pinned reduce_scatter.py bytes from reduce_scatter_mesh_fixed.py."""
    source = (HERE / "reduce_scatter_mesh_fixed.py").read_text()
    original = source.split("\n", 3)[3]
    a = original.index("@triton_dist.jit\ndef wait_for_gemm_shard(")
    b = original.index("def intra_node_scatter(", a)
    original = (original[:a] + original[b:]).replace(
        "    signal_bufs[rank % local_world_size].fill_(0)\n", "", 1
    )
    original = original.replace(
        "            with torch.cuda.stream(stream):\n                wait_for_gemm_shard[(1, )](scatter_signal_buf_intra_node[remote_local_rank], num_warps=1)",
        "            _wait_eq_cuda(scatter_signal_buf_intra_node[remote_local_rank], 1, stream)",
    )
    assert hashlib.sha256(original.encode()).hexdigest() == (
        "3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423"
    ), "pinned reduce_scatter.py digest mismatch"
    return original


def check_k21_ast(rs_tree):
    """Compare pinned add_continuous_kernel (RS:182-191) against K21.lean's quotation."""
    kernel = function(rs_tree, "add_continuous_kernel")
    assert kernel.lineno == 182 and kernel.end_lineno == 191, (kernel.lineno, kernel.end_lineno)
    assert [ast.unparse(d) for d in kernel.decorator_list] == ["triton.jit"]
    assert [a.arg for a in kernel.args.args] == ["lhs_ptr", "rhs_ptr", "out_ptr", "N", "BLOCK_SIZE"]
    assert ast.unparse(kernel.args.args[4].annotation) == "tl.constexpr"
    sys.path.insert(0, str(HERE.parents[3]))
    from scripts.bench.jit_correspondence import quotation
    k21_body = quotation((HERE / "K21.lean").read_text(), "addContinuous")[1]
    assert [ast.dump(s) for s in kernel.body] == statements(k21_body), "K21 add_continuous_kernel body mismatch"


K20 = "kernel_inter_node_p2p_for_same_local_rank"
K20_INTRA_PUT = "kernel_intra_node_p2p_put"


def check_k20(rs_text, k20_lean, t06_text):
    """K20 (RS:472-490) against K20.lean, and the RS:622 -> 632 -> 815 -> 818 suffix against T06:366 -> 376 -> 398 -> 406."""
    sys.path.insert(0, str(HERE.parents[3]))
    from scripts.bench.jit_correspondence import check
    abi = {"pointers": [["input", "bf16"], ["output", "bf16"]],
           "scalars": [[k, "integer"] for k in ("offset", "local_world_size", "M_per_rank", "N")], "constexpr": []}
    result = check(rs_text, k20_lean, K20, K20, "signature", abi)
    assert result["status"] == "PASS" and result["mode"] == "pasted_body", result
    rs, t06 = ast.parse(rs_text), ast.parse(t06_text)
    kernel = function(rs, K20)
    assert (kernel.lineno, kernel.end_lineno) == (472, 490), (kernel.lineno, kernel.end_lineno)
    t06_kernel = function(t06, K20)
    assert [ast.dump(x) for x in kernel.body] == [ast.dump(x) for x in t06_kernel.body[1:]], "K20 body differs from K12"
    assert ast.dump(kernel.args) == ast.dump(t06_kernel.args), "K20 parameters differ from K12"

    def launch(fn):
        call, = calls(fn, f"{K20}[grid]")
        return call
    k20, k12 = launch(function(rs, "reduce_scatter_for_each_node")), launch(function(t06, "reduce_scatter_for_each_node"))
    assert (k20.lineno, k12.lineno) == (622, 366), (k20.lineno, k12.lineno)
    assert ast.dump(k20) == ast.dump(k12), "K20 launch differs from the K12 launch"
    join, = [n for n in calls(function(rs, "reduce_scatter_for_each_node"), "stream.wait_stream")]
    assert join.lineno == 632 and ast.unparse(join) == "stream.wait_stream(reduction_stream)"
    host = function(rs, "reduce_scatter_multi_node")
    lines = rs_text.splitlines()
    assert lines[801].strip() == "current_stream = torch.cuda.current_stream()"
    assert lines[597].strip() == "stream = torch.cuda.current_stream()"
    barrier, = calls(host, "nvshmem_barrier_all_on_stream")
    reduce, = calls(host, "ring_reduce")
    assert (barrier.lineno, ast.unparse(barrier)) == (815, "nvshmem_barrier_all_on_stream(current_stream)")
    assert (reduce.lineno, ast.unparse(reduce)) == (818, "ring_reduce(rs_result_per_node, output, ctx.node_id, ctx.nnodes)")
    early, = [n for n in host.body if isinstance(n, ast.If) and ast.unparse(n.test) == "ctx.nnodes == 1"]
    assert early.lineno == 812 and isinstance(early.body[0], ast.Return)
    t06_host = function(t06, "reduce_scatter_multi_node")
    t06_barrier, = calls(t06_host, "nvshmem_barrier_all_on_stream")
    t06_reduce, = calls(t06_host, "ring_reduce")
    assert (t06_barrier.lineno, ast.unparse(t06_barrier)) == (398, "nvshmem_barrier_all_on_stream(stream)")
    assert (t06_reduce.lineno, ast.unparse(t06_reduce)) == (406, "ring_reduce(rs_resutl_per_node, output, ctx.node_id, ctx.nnodes)")
    # Same callees: T06 imports RS's ring_reduce, and both import the barrier from triton_dist.utils.
    imports = lambda tree: {(n.module, a.name) for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
    assert ("triton_dist.kernels.nvidia.reduce_scatter", "ring_reduce") in imports(t06)
    assert {("triton_dist.utils", "nvshmem_barrier_all_on_stream")} <= imports(rs) & imports(t06)
    assert "ring_reduce" in {f.name for f in rs.body if isinstance(f, ast.FunctionDef)}


def check_k20_sources():
    t06 = (HERE.parent / "T06" / "06-inter-node-reduce-scatter.py").read_text().split("\n", 3)[3]
    rs_text, lean = pinned_reduce_scatter_text(), (HERE / "K20.lean").read_text()
    check_k20(rs_text, lean, t06)
    mutations = [
        ("K20 Lean offset", rs_text, lean.replace("(offset + 1 + node_id)", "(offset + node_id)", 1), t06),
        ("RS:818 node index", rs_text.replace("ring_reduce(rs_result_per_node, output, ctx.node_id, ctx.nnodes)",
                                              "ring_reduce(rs_result_per_node, output, ctx.local_rank, ctx.nnodes)", 1), lean, t06),
        ("RS:815 stream", rs_text.replace("    nvshmem_barrier_all_on_stream(current_stream)\n",
                                          "    nvshmem_barrier_all_on_stream(ctx.reduction_stream)\n", 1), lean, t06),
    ]
    for label, a, b, c in mutations:
        assert (a, b, c) != (rs_text, lean, t06), label
        try:
            check_k20(a, b, c)
        except (AssertionError, ValueError, SyntaxError):
            continue
        raise AssertionError(f"mutation control NOT rejected: {label}")


def check_k20_repaired_ast(put_rs_text, lean_text):
    """Compare kernel_intra_node_p2p_put in reduce_scatter_mesh_put_fixed.py against K20Repaired.lean."""
    sys.path.insert(0, str(HERE.parents[3]))
    from scripts.bench.jit_correspondence import check
    abi = {"pointers": [["input", "bf16"], ["output", "bf16"]],
           "scalars": [[k, "integer"] for k in ("offset", "local_world_size", "M_per_rank", "N")], "constexpr": []}
    result = check(put_rs_text, lean_text, K20_INTRA_PUT, K20_INTRA_PUT, "intraSignature", abi)
    assert result["status"] == "PASS" and result["mode"] == "pasted_body", result
    tree = ast.parse(put_rs_text)
    kernel = function(tree, K20_INTRA_PUT)
    assert [ast.unparse(d) for d in kernel.decorator_list] == ["triton_dist.jit"]
    scatter = function(tree, "intra_node_scatter")
    scatter_calls = [ast.unparse(n.func) for n in ast.walk(scatter) if isinstance(n, ast.Call)]
    assert "cudart.cudaMemcpyAsync" not in scatter_calls, "cudaMemcpyAsync still present in repaired intra_node_scatter"
    put_call, = [
        n for n in ast.walk(scatter)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Subscript)
        and ast.unparse(n.func.value) == K20_INTRA_PUT
    ]
    assert ast.dump(put_call.func.slice) == ast.dump(ast.parse("(1,)", mode="eval").body), (
        "intra put launch grid must be (1,)"
    )
    assert [ast.unparse(a) for a in put_call.args] == [
        "i", "local_world_size", "M_per_rank", "N", "input_intra_node", "scatter_bufs_intra_node[local_rank]",
    ], [ast.unparse(a) for a in put_call.args]


def check_k20_repaired_sources():
    put_rs_text = (HERE / "reduce_scatter_mesh_put_fixed.py").read_text()
    lean_text = (HERE / "K20Repaired.lean").read_text()
    check_k20_repaired_ast(put_rs_text, lean_text)
    mutations = [
        ("K20Repaired Lean offset", put_rs_text,
         lean_text.replace("(offset + 1 + local_rank)", "(offset + local_rank)", 1)),
        ("K20Repaired Lean dst offset", put_rs_text,
         lean_text.replace("output + local_rank * nelem_per_rank", "output + remote_local_rank * nelem_per_rank", 1)),
        ("K20Repaired drop put call",
         put_rs_text.replace("kernel_intra_node_p2p_put[(1, )](", "other_put[(1, )](", 1), lean_text),
    ]
    for label, a, b in mutations:
        assert (a, b) != (put_rs_text, lean_text), label
        try:
            check_k20_repaired_ast(a, b)
        except (AssertionError, ValueError, SyntaxError):
            continue
        raise AssertionError(f"mutation control NOT rejected: {label}")


def check_k21():
    check_k21_ast(pinned_reduce_scatter())


def check_producer_repair(raw):
    """Check the entire repaired file and execute its exact scalar control on finite CTA orders."""
    repaired = (HERE / "08-overlapping-gemm-reduce-scatter-producer-fixed.py").read_bytes().split(b"\n", 3)[3]
    old, new = b'sem="release"', b'sem="acq_rel"'
    assert raw.count(old) == 1 and repaired == raw.replace(old, new), "producer variant must change only the RMW order"
    sys.path.insert(0, str(HERE.parents[3]))
    from scripts.bench.jit_correspondence import quotation
    original = quotation((HERE / "K19.lean").read_text(), "producer")[1]
    variant = quotation((HERE / "K19Repair.lean").read_text(), "producer")[1]
    assert original.count(old.decode()) == 1 and variant == original.replace(old.decode(), new.decode()), "typed source delta"

    check_producer_orders(repaired)


def check_producer_orders(source):
    from itertools import permutations
    from types import SimpleNamespace

    kernel = function(ast.parse(source), PRODUCER)
    kernel.decorator_list = []
    # Scalar dispatch and every K19 branch execute unchanged. The descriptor
    # and dot bindings record tile coordinates without modeling BF16 arithmetic.
    class Tile:
        T = None

        def to(self, dtype):
            assert dtype == "bf16"
            return self

    class Pointer:
        def __init__(self, name):
            self.name = name
            self.dtype = SimpleNamespace(element_ty="bf16")

        def __add__(self, offset):
            return self.name, offset

    class Descriptor:
        def __init__(self, ptr, **kwargs):
            self.name = ptr.name

        def load(self, offsets):
            return Tile()

        def store(self, offsets, value):
            assert self.name == "c" and isinstance(value, Tile)
            trace.append(("store", pid, *offsets))

    def increment(address, amount, *, sem, scope):
        name, chunk = address
        assert (name, amount, sem, scope) == ("counter", 1, "acq_rel", "gpu")
        previous = counters[chunk]
        counters[chunk] += amount
        trace.append(("add", pid, chunk, previous))
        return previous

    def notify(address, destination, *, signal, comm_scope):
        name, chunk = address
        assert (name, destination, signal, comm_scope) == ("ready", rank, 1, "gpu")
        trace.append(("set", pid, chunk, signal))

    tl = SimpleNamespace(constexpr=int, program_id=lambda axis: pid, cdiv=lambda a, b: (a + b - 1) // b,
                         make_tensor_descriptor=Descriptor, zeros=lambda *args, **kwargs: Tile(),
                         float32="fp32", dot=lambda a, b, acc: acc,
                         atomic_add=increment, where=lambda condition, yes, no: yes if condition else no)
    env = {"tl": tl, "dl": SimpleNamespace(rank=lambda: rank, num_ranks=lambda: 2, notify=notify)}
    exec(compile(ast.Module([kernel], []), "K19-producer-repair", "exec"), env)
    ptrs = [Pointer(name) for name in ("a", "b", "c", "ready", "counter")]
    for rank in range(2):
        for order in permutations(range(4)):
            counters, trace, expected = [0, 0], [], []
            contributors = [[], []]
            for pid in order:
                env[PRODUCER](*ptrs[:3], 256, 512, 64, *ptrs[3:], 2, 128, 256, 64, 8, False, 4)
                chunk = (pid % 2 + rank + 1) % 2
                old_value = len(contributors[chunk])
                contributors[chunk].append(pid)
                expected.extend([("store", pid, 128 * chunk, 256 * (pid // 2)), ("add", pid, chunk, old_value)])
                if old_value == 1:
                    expected.append(("set", pid, chunk, 1))
            assert trace == expected and counters == [2, 2], (rank, order, trace)
    print("K19 producer repair: complete source, 4 CTAs on each of 2 PEs, all 24 whole-CTA orders per PE.")


def _parse_lean_signature(lean_source):
    """Extract `def signature : CallSignature where ...` pointer/scalar/constexpr lists."""
    m = re.search(r"def signature : CallSignature where(.*?)(?=\n/--|\ndef )", lean_source, re.S)
    assert m is not None, "missing CallSignature definition"
    block = m.group(1)
    ptrs = re.findall(r'\("([^"]+)",\s*(\.[a-zA-Z0-9_]+)\)', block.split("scalars :=", 1)[0])
    scals = re.findall(r'\("([^"]+)",\s*(\.[a-zA-Z0-9_]+)\)', block.split("scalars :=", 1)[1].split("constexpr :=", 1)[0])
    consts = re.findall(r'"([^"]+)"', block.split("constexpr :=", 1)[1])
    return ptrs, scals, consts


def verify_repaired_ring(py_source, lean_source):
    """Verify verbatim AST, signature/ABI, and primitive correspondence for the repaired ring kernel."""
    tree = ast.parse(py_source)
    kernel = function(tree, REPAIRED_RING_KERNEL)
    assert [ast.unparse(d) for d in kernel.decorator_list] == ["triton_dist.jit"], "decorator mismatch"
    expected_params = [
        "rank", "num_ranks", "input_ptr", "input_flag_ptr",
        "symm_reduce_ptr", "symm_reduce_flag_ptr", "output_ptr", "N", "BLOCK_SIZE",
    ]
    assert [a.arg for a in kernel.args.args] == expected_params, "repaired ring parameter list mismatch"
    assert ast.unparse(kernel.args.args[8].annotation) == "tl.constexpr", "BLOCK_SIZE must be tl.constexpr"

    # Verify host wrapper launches single fused CTA grid = (1,) with matching argument order.
    wrapper = function(tree, "reduce_scatter_ring_fused_op")
    launch, = [
        n for n in ast.walk(wrapper)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Subscript)
        and ast.unparse(n.func.value) == REPAIRED_RING_KERNEL
    ]
    assert ast.dump(launch.func.slice) == ast.dump(ast.parse("(1,)", mode="eval").body), (
        "host launch grid must be (1,)"
    )
    assert [ast.unparse(a) for a in launch.args] == [
        "rank", "num_ranks", "input_tensor", "input_flag",
        "symm_reduce_tensor", "symm_reduce_flag", "output", "elems_per_rank",
    ], "host launch argument order mismatch"
    assert [(kw.arg, ast.unparse(kw.value)) for kw in launch.keywords] == [("BLOCK_SIZE", "block_size")], (
        "host launch BLOCK_SIZE keyword mismatch"
    )

    # Verify Lean CallSignature ABI matches the Python signature and BF16/int64 types.
    ptrs, scals, consts = _parse_lean_signature(lean_source)
    assert ptrs == [
        ("input_ptr", ".bf16"),
        ("input_flag_ptr", ".i64"),
        ("symm_reduce_ptr", ".bf16"),
        ("symm_reduce_flag_ptr", ".i64"),
        ("output_ptr", ".bf16"),
    ], f"CallSignature pointers mismatch: {ptrs}"
    assert scals == [("rank", ".integer"), ("num_ranks", ".integer"), ("N", ".integer")], (
        f"CallSignature scalars mismatch: {scals}"
    )
    assert consts == ["BLOCK_SIZE"], f"CallSignature constexpr mismatch: {consts}"
    assert set(expected_params) == {n for n, _ in ptrs} | {n for n, _ in scals} | set(consts), (
        "CallSignature/Python parameter set mismatch"
    )

    # Verify exact AST equality between Python kernel body and Lean `ringReduceScatterFused` quotation.
    sys.path.insert(0, str(HERE.parents[3]))
    from scripts.bench.jit_correspondence import quotation
    lean_body = quotation(lean_source, "ringReduceScatterFused")[1]
    assert [ast.dump(s) for s in kernel.body] == statements(lean_body), (
        "repaired ring Python/Lean AST mismatch"
    )

    # Verify exact required distributed synchronization & communication primitives.
    exact(kernel, "dl.wait", [
        'dl.wait(input_flag_ptr + segment, 1, scope="gpu", semantic="acquire", waitValue=1)',
    ])
    exact(kernel, "dl.consume_token", ["dl.consume_token(in_seg_ptr, token)"])
    exact(kernel, "libshmem_device.signal_wait_until", [
        "libshmem_device.signal_wait_until(symm_reduce_flag_ptr + segment, libshmem_device.NVSHMEM_CMP_EQ, 1)",
    ])
    exact(kernel, "__syncthreads", ["__syncthreads()"])
    exact(kernel, "libshmem_device.putmem_signal_nbi_block", [
        "libshmem_device.putmem_signal_nbi_block("
        "red_seg_ptr, in_seg_ptr, N * 2, symm_reduce_flag_ptr + segment, 1, "
        "libshmem_device.NVSHMEM_SIGNAL_SET, to_rank)",
        "libshmem_device.putmem_signal_nbi_block("
        "red_seg_ptr, red_seg_ptr, N * 2, symm_reduce_flag_ptr + segment, 1, "
        "libshmem_device.NVSHMEM_SIGNAL_SET, to_rank)",
    ])


def check_repaired_ring():
    """Verify repaired device ring source against K21RepairedRing.lean plus mutation rejection controls."""
    py_source = (HERE / REPAIRED_RING_PY).read_text()
    lean_source = (HERE / REPAIRED_RING_LEAN).read_text()
    verify_repaired_ring(py_source, lean_source)

    # Built-in mutation rejection controls (each must be rejected with
    # AssertionError, SyntaxError, or ValueError). Note: the four paired edits
    # (relaxed, SIGNAL_ADD, to_rank->rank, dropping __syncthreads) mutate Python
    # and Lean identically and are rejected by the `exact()` primitive text pins
    # rather than the AST comparison or Lean; the other two (dropping dl.wait in
    # Lean only, mutating input_flag_ptr .i64->.i32) are rejected by the AST and
    # CallSignature checks. Semantic changes that match in both Python and Lean
    # without hitting `exact()` are caught by the Lean proof in K21RepairedRing.lean.
    mutations = [
        (
            "drop dl.wait in Lean quotation",
            py_source,
            lean_source.replace(
                '        token = dl.wait(input_flag_ptr + segment, 1, scope="gpu", semantic="acquire", waitValue=1)\n',
                "",
                1,
            ),
        ),
        (
            "weaken semantic=acquire to relaxed in both Python and Lean",
            py_source.replace('semantic="acquire"', 'semantic="relaxed"', 1),
            lean_source.replace('semantic="acquire"', 'semantic="relaxed"', 1),
        ),
        (
            "change NVSHMEM_SIGNAL_SET to NVSHMEM_SIGNAL_ADD in both Python and Lean",
            py_source.replace("NVSHMEM_SIGNAL_SET", "NVSHMEM_SIGNAL_ADD", 1),
            lean_source.replace("NVSHMEM_SIGNAL_SET", "NVSHMEM_SIGNAL_ADD", 1),
        ),
        (
            "alter putmem_signal_nbi_block peer argument to_rank -> rank in both Python and Lean",
            py_source.replace("                to_rank,\n", "                rank,\n", 1),
            lean_source.replace("                to_rank,\n", "                rank,\n", 1),
        ),
        (
            "drop __syncthreads() in both Python and Lean",
            py_source.replace("                __syncthreads()\n", "", 1),
            lean_source.replace("                __syncthreads()\n", "", 1),
        ),
        (
            "ABI mismatch: input_flag_ptr .i64 -> .i32 in Lean CallSignature",
            py_source,
            lean_source.replace('("input_flag_ptr", .i64)', '("input_flag_ptr", .i32)', 1),
        ),
    ]
    for label, mut_py, mut_lean in mutations:
        assert (mut_py != py_source) or (mut_lean != lean_source), f"no-op mutation: {label}"
        rejected = False
        try:
            verify_repaired_ring(mut_py, mut_lean)
        except (AssertionError, SyntaxError, ValueError):
            rejected = True
        assert rejected, f"mutation control NOT rejected: {label}"


def verify_rs612_ring_reduce(rs_text, t06_final_text):
    """Pin RS:612-613 ring_reduce call site, num_reduction_sms=15 default, RS:638-790 == T06/reduce_scatter_final.py, and host dispatch for num_sms in {-1, 15}."""
    from types import SimpleNamespace

    rs = ast.parse(rs_text)
    rs_lines = rs_text.splitlines()
    # 1. Exact RS:638-790 byte-for-byte identity with T06/reduce_scatter_final.py.
    rs_ring_block = "\n".join(rs_lines[637:790])
    assert rs_ring_block == t06_final_text.rstrip("\n"), "RS:638-790 differs from T06/reduce_scatter_final.py"

    # 2. Pin create_reduce_scater_2d_ctx default num_reduction_sms=15.
    ctx_fn = function(rs, "create_reduce_scater_2d_ctx")
    assert [a.arg for a in ctx_fn.args.args][-1] == "num_reduction_sms", "missing num_reduction_sms param"
    assert len(ctx_fn.args.defaults) == 1 and ast.unparse(ctx_fn.args.defaults[0]) == "15", (
        "num_reduction_sms default mismatch"
    )

    # 3. Pin RS:607-613 inside reduce_scatter_for_each_node.
    for_each = function(rs, "reduce_scatter_for_each_node")
    bar_call, = calls(for_each, "nvshmem_barrier_all_on_stream")
    assert bar_call.lineno == 608 and ast.unparse(bar_call) == "nvshmem_barrier_all_on_stream(stream)"
    wait_call, = calls(for_each, "reduction_stream.wait_stream")
    assert wait_call.lineno == 609 and ast.unparse(wait_call) == "reduction_stream.wait_stream(stream)"
    red_call, = calls(for_each, "ring_reduce")
    assert red_call.lineno == 612, red_call.lineno
    assert [ast.unparse(a) for a in red_call.args] == [
        "scatter_bufs_intra_node[local_rank]",
        "reduce_out_buf",
        "local_rank",
        "local_world_size",
    ], [ast.unparse(a) for a in red_call.args]
    assert [(kw.arg, ast.unparse(kw.value)) for kw in red_call.keywords] == [
        ("num_sms", "-1 if n == nnodes - 1 else num_reduction_sms")
    ], [(kw.arg, ast.unparse(kw.value)) for kw in red_call.keywords]

    # 4. Replay ring_reduce / ring_reduce_tma / ring_reduce_non_tma host dispatch for num_sms=-1 and num_sms=15.
    wrapper_fns = [function(rs, name) for name in ("ring_reduce_non_tma", "ring_reduce_tma", "ring_reduce")]
    recorded = []

    class FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                g = grid(kwargs) if callable(grid) else grid
                recorded.append((self.name, g, args[2:], kwargs))
            return launch

    class FakeTensor:
        def __init__(self, shape):
            self.shape = shape

    tma_flag = [False]
    env = {
        "torch": SimpleNamespace(Tensor=FakeTensor, empty=lambda *a, **k: None, int8="i8"),
        "triton": SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            set_allocator=lambda fn: None,
        ),
        "has_tma": lambda: tma_flag[0],
        "kernel_ring_reduce_non_tma": FakeKernel("non_tma"),
        "kernel_ring_reduce_tma": FakeKernel("tma"),
    }
    exec(compile(ast.Module(wrapper_fns, []), "RS:710-790", "exec"), env)
    inp = FakeTensor((512, 2048))
    out = FakeTensor((256, 2048))

    # Non-TMA: num_sms=-1 -> 16 CTAs; num_sms=15 -> 15 CTAs (BLOCK_SIZE=32768, num_warps=32).
    tma_flag[0] = False
    recorded.clear()
    env["ring_reduce"](inp, out, 1, 2, num_sms=-1)
    env["ring_reduce"](inp, out, 1, 2, num_sms=15)
    assert recorded == [
        ("non_tma", (16,), (256 * 2048, 1, 2), {"BLOCK_SIZE": 32768, "num_warps": 32}),
        ("non_tma", (15,), (256 * 2048, 1, 2), {"BLOCK_SIZE": 32768, "num_warps": 32}),
    ], recorded

    # TMA: num_sms=-1 -> 32 CTAs (256x64, 4 warps); num_sms=15 -> 15 CTAs (256x128, 8 warps).
    tma_flag[0] = True
    recorded.clear()
    env["ring_reduce"](inp, out, 1, 2, num_sms=-1)
    env["ring_reduce"](inp, out, 1, 2, num_sms=15)
    assert recorded == [
        ("tma", (32,), (256, 2048, 1, 2), {"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 64, "num_warps": 4}),
        ("tma", (15,), (256, 2048, 1, 2), {"BLOCK_SIZE_M": 256, "BLOCK_SIZE_N": 128, "num_warps": 8}),
    ], recorded


def check_rs612_ring_reduce():
    """Check RS:612 ring_reduce link against T06/reduce_scatter_final.py (+ 5 mutation controls)."""
    rs_text = pinned_reduce_scatter_text()
    t06_final = (HERE.parent / "T06" / "reduce_scatter_final.py").read_text().split("\n", 3)[3]
    verify_rs612_ring_reduce(rs_text, t06_final)

    mutations = [
        ("num_reduction_sms default 15 -> 16",
         rs_text.replace("num_reduction_sms=15", "num_reduction_sms=16", 1), t06_final),
        ("RS:613 num_sms branch -> always -1",
         rs_text.replace("num_sms=-1 if n == nnodes - 1 else num_reduction_sms", "num_sms=-1", 1), t06_final),
        ("RS:773 TMA capped BLOCK_SIZE_N 128 -> 64",
         rs_text.replace("BLOCK_SIZE_N=128,", "BLOCK_SIZE_N=64,", 1), t06_final),
        ("RS:790 non-TMA unbounded 16 -> 15",
         rs_text.replace("16 if num_sms == -1 else num_sms", "15 if num_sms == -1 else num_sms", 1), t06_final),
        ("RS:612 begin_idx local_rank -> node_id",
         rs_text.replace("ring_reduce(scatter_bufs_intra_node[local_rank], reduce_out_buf, local_rank, local_world_size,",
                         "ring_reduce(scatter_bufs_intra_node[local_rank], reduce_out_buf, node_id, local_world_size,", 1),
         t06_final),
    ]
    for label, mut_rs, mut_t06 in mutations:
        assert (mut_rs, mut_t06) != (rs_text, t06_final), f"no-op mutation: {label}"
        rejected = False
        try:
            verify_rs612_ring_reduce(mut_rs, mut_t06)
        except (AssertionError, SyntaxError, ValueError):
            rejected = True
        assert rejected, f"mutation control NOT rejected: {label}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="inspect the pinned imported RS and host helpers")
    parser.add_argument("--whole", action="store_true", help="exercise the complete K19 computational body")
    args = parser.parse_args()
    raw = (HERE / TUTORIAL).read_bytes().split(b"\n", 3)[3]
    assert hashlib.sha256(raw).hexdigest() == "a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb"
    source = raw.decode()
    check_sources(source, (HERE / "Kernels.lean").read_text())
    check_producer_repair(raw)
    check_k20_sources()
    check_k20_repaired_sources()
    check_k21()
    check_repaired_ring()
    check_rs612_ring_reduce()
    if args.checkout:
        check_readers(args.checkout)
    if args.whole:
        subprocess.run([sys.executable, str(HERE.parents[3] / "scripts/bench/probe_t08_k19.py"),
                        str(HERE / TUTORIAL)], check=True)
    print("Pinned T08 producer, rank bindings, K20 body and RS:622-818 suffix (+ 3 mutation controls), K20 repaired intra-node put (+ 3 mutation controls), K21 body, repaired device ring source (+ 6 mutation controls), RS:612 ring_reduce link (+ 5 mutation controls), and source-to-Lean publication loop match.")


if __name__ == "__main__":
    main()
