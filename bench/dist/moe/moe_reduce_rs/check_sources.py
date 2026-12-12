"""Check all D4 JIT sources, synchronization slices and the stale-flag repair."""
import argparse
import ast
import copy
import hashlib
import re
import sys
from pathlib import Path
import subprocess
import tempfile
import textwrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.jit_correspondence import check_statement_function

FILE = "moe_reduce_rs.py"
UTILS_FILE = "moe_utils.py"
UTILS_SHA256 = "889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d"
REDUCE_TOPK = "reduce_topk_non_tma_kernel"
SLICES = {"nonPersistentPublish": (240, 246),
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


PRODUCERS = ("moe_gather_rs_grouped_gemm_kernel", "moe_gather_rs_grouped_gemm_persistent_kernel")
REPAIRED_COUNTERS = {
    PRODUCERS[0]: ("ordinary", "counter_ptr + group_id", "gpu"),
    PRODUCERS[1]: ("persistent", "counter_ptr + group_id", "gpu"),
    "reduce_topk_reduce_scatter_ring_intra_node_kernel": ("ring", "counter_this_chunk_ptr + segment", "sys"),
}


def check_ring_fence(fixed):
    """Verify on the AST that `libshmem_device.fence()` sits inside `if value == npid - 1:`,
    after `atomic_add(..., scope='sys', semantic='acq_rel')` and directly before
    `libshmem_device.signal_op(...)`."""
    tree = ast.parse(fixed)
    kernel, = [f for f in tree.body
               if getattr(f, "name", "") == "reduce_topk_reduce_scatter_ring_intra_node_kernel"]
    fences = [n for n in ast.walk(kernel)
              if isinstance(n, ast.Call) and ast.unparse(n.func) == "libshmem_device.fence" and not n.args and not n.keywords]
    assert len(fences) == 1, ("expected exactly one libshmem_device.fence() in ring kernel", len(fences))
    fence_call = fences[0]
    elected, = [g for g in ast.walk(kernel) if isinstance(g, ast.If) and g.body
                and any(isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
                        and ast.unparse(s.value.func) == "atomic_add" for s in g.body)]
    assert ast.unparse(elected.test) == "thread_idx == 0", ast.unparse(elected.test)
    assert len(elected.body) == 2, ("unexpected statements in ring elected branch", len(elected.body))
    add_stmt, last_if = elected.body
    assert isinstance(add_stmt, ast.Assign) and isinstance(add_stmt.value, ast.Call)
    assert ast.unparse(add_stmt.value.func) == "atomic_add"
    assert [ast.unparse(a) for a in add_stmt.value.args] == ["counter_this_chunk_ptr + segment", "1"]
    kwargs = {kw.arg: kw.value for kw in add_stmt.value.keywords}
    assert kwargs["scope"].value == "sys" and kwargs["semantic"].value == "acq_rel"
    assert isinstance(last_if, ast.If) and ast.unparse(last_if.test) == "value == npid - 1" and not last_if.orelse
    assert len(last_if.body) == 2, ("expected fence then signal_op inside if value == npid - 1", len(last_if.body))
    fence_stmt, sig_stmt = last_if.body
    assert isinstance(fence_stmt, ast.Expr) and fence_stmt.value is fence_call
    assert isinstance(sig_stmt, ast.Expr) and isinstance(sig_stmt.value, ast.Call)
    assert ast.unparse(sig_stmt.value.func) == "libshmem_device.signal_op"
    assert [ast.unparse(a) for a in sig_stmt.value.args] == [
        "symm_signal_this_chunk_ptr + segment", "1", "libshmem_device.NVSHMEM_SIGNAL_SET", "peer"
    ]


def check_host(original, fixed):
    # Match the whole module after the approved host move, three counter edits, and ring fence.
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
    quotations = (HERE / "Proofs" / "RepairedProducers.lean").read_text()
    for name, (decl, pointer, scope) in REPAIRED_COUNTERS.items():
        kernel, = [f for f in tree.body if getattr(f, "name", "") == name]
        add, = [x for x in ast.walk(kernel) if isinstance(x, ast.Call) and ast.unparse(x.func) == "atomic_add"]
        assert [ast.unparse(a) for a in add.args] == [pointer, "1"]
        kwargs = {kw.arg: kw.value for kw in add.keywords}
        assert kwargs["scope"].value == scope and kwargs["semantic"].value == "release"
        kwargs["semantic"].value = "acq_rel"
        branch, = [g for g in ast.walk(kernel) if isinstance(g, ast.If) and g.body
                   and isinstance(g.body[0], ast.Assign) and g.body[0].value is add]
        assert ast.unparse(branch.test) in {"thread_idx == 0", "tid(0) == 0"}
        if name == "reduce_topk_reduce_scatter_ring_intra_node_kernel":
            assert len(branch.body) == 2 and isinstance(branch.body[1], ast.If)
            last_if = branch.body[1]
            assert ast.unparse(last_if.test) == "value == npid - 1" and len(last_if.body) == 1
            assert isinstance(last_if.body[0], ast.Expr) and isinstance(last_if.body[0].value, ast.Call)
            assert ast.unparse(last_if.body[0].value.func) == "libshmem_device.signal_op"
            last_if.body.insert(0, ast.parse("libshmem_device.fence()").body[0])
        quoted = quotations.split("def " + decl + " (", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
        assert nodes(quoted) == [ast.dump(stmt) for stmt in branch.body], (name, "elected body")
    assert ast.dump(tree) == ast.dump(ast.parse(fixed)), "fixed program differs outside the approved edits"
    assert position("ctx.gemm_done_flag.zero_") < position("ctx.reduce_stream.wait_stream")
    check_ring_fence(fixed)


def check_ring_fence_controls(original, fixed):
    """Three reverse controls for the ring fence must all be refused by both the AST check and whole-module check."""
    elected_block = (
        "            if thread_idx == 0:\n"
        '                value = atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="acq_rel")\n'
        "                if value == npid - 1:  # all done.\n"
        "                    libshmem_device.fence()\n"
        "                    libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1,\n"
        "                                              libshmem_device.NVSHMEM_SIGNAL_SET, peer)\n"
    )
    assert fixed.count(elected_block) == 1, "ring elected block with fence not found uniquely"
    controls = [
        ("fence missing",
         "            if thread_idx == 0:\n"
         '                value = atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="acq_rel")\n'
         "                if value == npid - 1:  # all done.\n"
         "                    libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1,\n"
         "                                              libshmem_device.NVSHMEM_SIGNAL_SET, peer)\n"),
        ("fence before counter atomic",
         "            if thread_idx == 0:\n"
         "                libshmem_device.fence()\n"
         '                value = atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="acq_rel")\n'
         "                if value == npid - 1:  # all done.\n"
         "                    libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1,\n"
         "                                              libshmem_device.NVSHMEM_SIGNAL_SET, peer)\n"),
        ("fence outside if value == npid - 1",
         "            if thread_idx == 0:\n"
         '                value = atomic_add(counter_this_chunk_ptr + segment, 1, scope="sys", semantic="acq_rel")\n'
         "                libshmem_device.fence()\n"
         "                if value == npid - 1:  # all done.\n"
         "                    libshmem_device.signal_op(symm_signal_this_chunk_ptr + segment, 1,\n"
         "                                              libshmem_device.NVSHMEM_SIGNAL_SET, peer)\n"),
    ]
    for label, replacement in controls:
        mutated = fixed.replace(elected_block, replacement, 1)
        for checker_name, checker in [("check_ring_fence", lambda s: check_ring_fence(s)),
                                      ("check_host", lambda s: check_host(original, s))]:
            try:
                checker(mutated)
            except AssertionError:
                continue
            raise AssertionError(f"ring fence reverse control accepted by {checker_name}: {label}")


def check_reference(source):
    """Bind the post-GEMM spec to the tensor, axes and destination in the non-overlapped entry."""
    host = next(fn for fn in ast.parse(source).body
                if getattr(fn, "name", "") == "run_moe_reduce_rs_triton_non_overlap")
    assignments = {ast.unparse(stmt.targets[0]): stmt for stmt in host.body
                   if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1}
    for left, right in [
        ("(M, K_per_rank)", "x.shape"), ("N", "weights.shape[-1]"),
        ("topk", "chosen_experts.shape[1]"), ("ntokens", "M // topk"),
        ("ntokens_per_rank", "ntokens // torch.distributed.get_world_size()"),
        ("grouped_gemm_out", "torch.empty((M, N), dtype=x.dtype, device=torch.cuda.current_device())"),
        ("out", "torch.empty((ntokens_per_rank, N), dtype=x.dtype, device=torch.cuda.current_device())"),
    ]:
        expression = ast.parse(right, mode="eval").body
        assert left in assignments and ast.dump(assignments[left].value) == ast.dump(expression), left
    launches = [call for call in ast.walk(host) if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Subscript) and isinstance(call.func.value, ast.Name)]
    assert {call.func.value.id for call in launches} == {"moe_grouped_gemm_kernel", "moe_grouped_gemm_persistent_kernel"}
    assert len(launches) == 2 and all(ast.unparse(call.args[2]) == "grouped_gemm_out" for call in launches)
    expected = nodes("""
        out_reduce_topk = torch.sum(grouped_gemm_out.reshape(ntokens, topk, N), dim=1, keepdim=False)
        torch.distributed.reduce_scatter_tensor(out, out_reduce_topk)
        return out
    """)
    assert [ast.dump(stmt) for stmt in host.body[-3:]] == expected, "D4 reference sum or scatter changed"


def check_producer_pointers(source, lean):
    """Follow actual host arguments through both launches to the producer signature."""
    functions = {f.name: f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)}
    wrapper = functions["moe_gather_rs_grouped_gemm"]

    def arguments(caller, callee, kernel=False):
        def matches(call):
            name = call.func
            if kernel:
                if not isinstance(name, ast.Subscript):
                    return False
                name = name.value
            return isinstance(name, ast.Name) and name.id == callee.name
        call, = [x for x in ast.walk(caller) if isinstance(x, ast.Call) and matches(x)]
        return {formal.arg: ast.unparse(actual) for formal, actual in zip(callee.args.args, call.args)}

    context = functions["create_moe_rs_context"]
    dtype_of = {target.id: ast.unparse(kw.value)
                for stmt in context.body if isinstance(stmt, ast.Assign)
                for target in stmt.targets if isinstance(target, ast.Name)
                if isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func) == "torch.zeros"
                for kw in stmt.value.keywords if kw.arg == "dtype"}
    returned, = [x.value for x in context.body if isinstance(x, ast.Return)]
    fields = {"ctx." + kw.arg: ast.unparse(kw.value) for kw in returned.keywords}
    host = arguments(functions["run_moe_reduce_rs"], wrapper)
    signature = lean.split("def producerSig : CallSignature where", 1)[1].split("scalars :=", 1)[0]
    declared = re.findall(r'\("([^"]+)", \.(\w+)\)', signature)
    assert [name for name, _ in declared] == ["counter_ptr", "barrier_ptr"], "producer pointer names"
    for kernel_name in PRODUCERS:
        actual = arguments(wrapper, functions[kernel_name], kernel=True)
        for name, dtype in declared:
            allocation = fields[host[actual[name]]]
            host_dtype = dtype_of[allocation]
            assert host_dtype == "torch.int32" and dtype == "i32", (kernel_name, name, dtype, allocation, host_dtype)


A2A = "reduce_topk_reduce_scatter_a2a_intra_node_kernel"


def check_a2a(kernel, lean, source):
    """The complete a2a consumer quotation equals the pinned body without its docstring and its
    pointer alignment hint, with the host's `use_cooperative=True` substituted. Its call
    signature lists the kernel's pointers, scalars and remaining constexprs in order."""
    host, = [f for f in ast.parse(source).body if getattr(f, "name", "") == A2A[:-len("_kernel")]]
    flags = [kw.value for c in ast.walk(host) if isinstance(c, ast.Call) for kw in c.keywords
             if kw.arg == "use_cooperative"]
    assert len(flags) == 1 and isinstance(flags[0], ast.Constant) and flags[0].value is True, "host use_cooperative"
    quoted = lean.split("def a2aConsumerBody", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
    assert ast.get_docstring(kernel, clean=False) is not None, "expected the a2a kernel docstring"
    pinned = copy.deepcopy(kernel)
    barrier, = [c for c in ast.walk(pinned) if isinstance(c, ast.Call) and ast.unparse(c.func) == "barrier_on_this_grid"]
    assert ast.unparse(barrier.args[1]) == "use_cooperative"
    barrier.args[1] = ast.Constant(True)
    hints = [stmt for stmt in ast.walk(pinned) if isinstance(stmt, ast.Assign)
             and ast.unparse(stmt) == "out_ptr = tl.multiple_of(out_ptr, 16)"]
    assert len(hints) == 1, "expected one pointer alignment hint"
    for parent in ast.walk(pinned):
        if isinstance(parent, (ast.For, ast.If, ast.FunctionDef)) and hints[0] in parent.body:
            parent.body.remove(hints[0])
    assert nodes(quoted) == [ast.dump(stmt) for stmt in pinned.body[1:]], "a2aConsumerBody differs from the pinned body"
    sig = lean.split("def a2aConsumerSig : CallSignature where", 1)[1].split("\n\n", 1)[0]
    pointers, scalars, constexpr = (re.findall(r'"([^"]+)"', part) for part in
                                    re.split(r"\n  (?:scalars|constexpr) :=", sig.split("pointers :=", 1)[1]))
    args = [a.arg for a in kernel.args.args]
    consts = [a.arg for a in kernel.args.args if a.annotation]
    assert pointers == [a for a in args if a.endswith("_ptr")], ("a2a pointers", pointers)
    assert scalars == [a for a in args if a not in consts and not a.endswith("_ptr")], ("a2a scalars", scalars)
    assert constexpr == [c for c in consts if c != "use_cooperative"], ("a2a constexpr", constexpr)


def check_a2a_controls(kernel, lean, source):
    """Each single edit of the quotation must be rejected."""
    edits = [("token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope=\"gpu\", semantic=\"acquire\", waitValue=1)",
              "token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope=\"gpu\", semantic=\"relaxed\", waitValue=1)"),
             ("  barrier_on_this_grid(grid_barrier_ptr, True)\n", ""),
             ("barrier_on_this_grid(grid_barrier_ptr, True)", "barrier_on_this_grid(grid_barrier_ptr, False)"),
             ("output_ptrs = out_ptr + dst_segment", "output_ptrs = out_ptr + src_segment"),
             ("out_ptr = dl.symm_at(reduced_topk_this_chunk_ptr, peer)",
              "out_ptr = dl.symm_at(reduced_topk_this_chunk_ptr, rank)"),
             ('("symm_barrier_ptr", .i64)]', '("symm_barrier_ptr", .i64), ("output_ptr", .fp16)]')]
    head, tail = lean.split("def a2aConsumerSig", 1)
    for old, new in edits:
        assert tail.count(old) == 1, old
        try:
            check_a2a(kernel, head + "def a2aConsumerSig" + tail.replace(old, new), source)
        except AssertionError:
            continue
        raise AssertionError(f"a2a control accepted: {old!r}")


def check_reduce_topk(utils_source, lean, ring_kernel):
    """AST-compare `reduceTopkNoBiasBody`/`reduceTopkBiasBody` and their signatures against
    `reduce_topk_non_tma_kernel` in `moe_utils.py` (`7908e4e:396-435`), and check the ring
    caller's `rid == 0` (`bias_ptr = 0`) and `rid != 0` (`bias_ptr` non-null) call sites."""
    utils_kernels = parse_roots(utils_source)
    assert REDUCE_TOPK in utils_kernels, f"missing {REDUCE_TOPK} in {UTILS_FILE}"
    fn = utils_kernels[REDUCE_TOPK]
    # Verify ring kernel calls reduce_topk_non_tma_kernel twice: rid==0 with bias=0, else with bias_ptr.
    calls = [c for c in ast.walk(ring_kernel) if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Name) and c.func.id == REDUCE_TOPK]
    assert len(calls) == 2, ("expected 2 ring helper calls", len(calls))
    assert ast.unparse(calls[0].args[1]) == "0", ("rid==0 bias arg", ast.unparse(calls[0].args[1]))
    assert ast.unparse(calls[1].args[1]) == "bias_ptr", ("rid!=0 bias arg", ast.unparse(calls[1].args[1]))

    def specialize(keep_bias):
        pinned = copy.deepcopy(fn)
        # Locate the single `if bias_ptr:` guard inside the `for n in range(...)` loop.
        loop, = [s for s in pinned.body if isinstance(s, ast.For)]
        guards = [(i, s) for i, s in enumerate(loop.body)
                  if isinstance(s, ast.If) and ast.unparse(s.test) == "bias_ptr" and not s.orelse]
        assert len(guards) == 1, "expected one `if bias_ptr:` guard"
        idx, guard = guards[0]
        if keep_bias:
            loop.body[idx:idx + 1] = guard.body
        else:
            del loop.body[idx]
        return [ast.dump(stmt) for stmt in pinned.body]

    args = [a.arg for a in fn.args.args]
    consts = [a.arg for a in fn.args.args if a.annotation]
    for decl_body, decl_sig, keep_bias in [
        ("reduceTopkNoBiasBody", "reduceTopkNoBiasSig", False),
        ("reduceTopkBiasBody", "reduceTopkBiasSig", True),
    ]:
        quoted = lean.split(f"def {decl_body}", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
        assert nodes(quoted) == specialize(keep_bias), f"{decl_body} differs from pinned {REDUCE_TOPK}"
        sig = lean.split(f"def {decl_sig} : CallSignature where", 1)[1].split("\n\n", 1)[0]
        pointers, scalars, constexpr = (
            re.findall(r'"([^"]+)"', part)
            for part in re.split(r"\n  (?:scalars|constexpr) :=", sig.split("pointers :=", 1)[1])
        )
        expected_ptrs = [a for a in args if a.endswith("_ptr") and (keep_bias or a != "bias_ptr")]
        expected_scalars = [a for a in args if a not in consts and not a.endswith("_ptr")]
        assert pointers == expected_ptrs, (decl_sig, "pointers", pointers, expected_ptrs)
        assert scalars == expected_scalars, (decl_sig, "scalars", scalars, expected_scalars)
        assert constexpr == consts, (decl_sig, "constexpr", constexpr, consts)


def check_reduce_topk_controls(utils_source, lean, ring_kernel):
    """Each single edit of the `reduce_topk_non_tma_kernel` quotations or signatures must fail."""
    def replace_in_decl(text, decl, old, new):
        anchor = f"def {decl}"
        pre, rest = text.split(anchor, 1)
        next_decl = rest.find("\ndef ")
        block, after = (rest, "") if next_decl == -1 else (rest[:next_decl], rest[next_decl:])
        assert block.count(old) == 1, (decl, old)
        return pre + anchor + block.replace(old, new, 1) + after

    controls = [
        ("reduceTopkNoBiasBody", "for i in range(1, TOPK):", "for i in range(0, TOPK):"),
        ("reduceTopkNoBiasBody",
         "tl.store(output_ptr + offs_out, reduced_topk, mask=mask)",
         "tl.store(input_ptr + offs_out, reduced_topk, mask=mask)"),
        ("reduceTopkNoBiasSig", '("output_ptr", .fp16)]', '("output_ptr", .fp16), ("bias_ptr", .fp16)]'),
        ("reduceTopkBiasBody", "      reduced_topk += bias\n", ""),
        ("reduceTopkBiasBody",
         "tl.store(output_ptr + offs_out, reduced_topk, mask=mask)",
         "tl.store(output_ptr + offs_in, reduced_topk, mask=mask)"),
        ("reduceTopkBiasSig", '("bias_ptr", .fp16), ', ""),
    ]
    for decl, old, new in controls:
        mutated = replace_in_decl(lean, decl, old, new)
        try:
            check_reduce_topk(utils_source, mutated, ring_kernel)
        except AssertionError:
            continue
        raise AssertionError(f"{decl} control accepted: {old!r}")


def check(source, fixed, lean, utils_source=None):
    kernels = parse_roots(source)
    assert kernels.keys() == EXPECTED.keys()
    for name, f in kernels.items():
        seen = sorted(n.lineno for n in ast.walk(f) if isinstance(n, ast.Call) and ast.unparse(n.func) in SYNC)
        assert tuple(seen) == EXPECTED[name], (name, seen)
    lines = source.splitlines()
    for name, (start, stop) in SLICES.items():
        body = lean.split(f"def {name} ", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
        assert nodes(body) == nodes("\n".join(lines[start-1:stop])), name
    check_a2a(kernels[A2A], lean, source)
    check_a2a_controls(kernels[A2A], lean, source)
    if utils_source is not None:
        ring_kernel = kernels["reduce_topk_reduce_scatter_ring_intra_node_kernel"]
        check_reduce_topk(utils_source, lean, ring_kernel)
        check_reduce_topk_controls(utils_source, lean, ring_kernel)
    helper = (ROOT / "VeriTile/Dist/Frontend/TritonExt/SourceHelpers.lean").read_text()
    fn = copy.deepcopy(kernels["swizzle_2d_by_group_n"])
    assert ast.get_docstring(fn, clean=False) is not None, "expected leading swizzle docstring"
    del fn.body[0]
    decl, = re.findall(r"^def swizzleN\b.*?^\}", helper, re.MULTILINE | re.DOTALL)
    match = check_statement_function(ast.unparse(fn), decl, fn.name, "swizzleN")
    assert match["statements"] == 6
    check_producer_pointers(source, lean)
    check_host(source, fixed)
    check_ring_fence_controls(source, fixed)
    check_reference(source)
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


def check_repair_controls(fixed):
    """Verify default-A14 refusal of both fixed producers and persistent election under E5 opt-out."""
    template = (HERE.parent / "ControlKernels.lean").read_text()
    header = 'import bench.dist.moe.moe_reduce_rs.Proofs.CounterRepair\n' + template.split(
        "namespace " + PRODUCERS[0] + "\n", 1)[0]
    source = fixed.splitlines()
    roots = parse_roots(fixed)
    parts = [header]
    directive = "set_option tritonDist.inferImplicitRegions false in"
    for name in PRODUCERS:
        section = template.split("namespace " + name + "\n", 1)[1].split("\nend " + name, 1)[0]
        preamble, quoted = section.split("] in triton {\n", 1)
        fn = roots[name]
        body = "\n".join(source[fn.body[0].lineno - 1:fn.end_lineno])
        assert preamble.count(directive) == 1, f"{name}: expected one {directive}"
        assert quoted.rstrip().endswith("}")
        if name == PRODUCERS[0]:
            guarded = preamble.replace(
                directive,
                "/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/\n#guard_msgs in",
            )
            parts.extend(["namespace " + name, guarded + "] in triton {\n" + body + "\n}", "end " + name])
        else:
            # Default A14 refuses the inline `if tid(0) == 0:` inside the persistent loop (#1213);
            # the opted-out E5 declaration is used below for `persistentElection` only.
            defs_before, kernel_after = preamble.split(directive, 1)
            guarded_kernel = (
                "/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/\n"
                "#guard_msgs in"
                + kernel_after.replace("\ndef kernel\n", "\nprivate def kernelDefaultA14\n", 1)
            )
            parts.extend([
                "namespace " + name,
                defs_before + guarded_kernel + "] in triton {\n" + body + "\n}",
                directive + kernel_after + "] in triton {\n" + body + "\n}",
                "end " + name,
            ])
    parts.append("""
private def fullPersistent := moe_gather_rs_grouped_gemm_persistent_kernel.kernel
  "a" "b" "c" "scale" "gather" "expert" "rows" "counter" "ready"
  256 64 2 64 1 16384 256 1 256 1 (fun _ => 0)
open VeriTile.Dist VeriTile.Bench.MoeReduceRS.CounterRepair
set_option maxRecDepth 20000 in
example : persistentElection fullPersistent (.thread ⟨0,[1]⟩ 0 0) =
    some (some (.access .update ⟨.global 0,"counter",0⟩ (.atomic .gpu .acqRel))) ∧
    persistentElection fullPersistent (.thread ⟨0,[1]⟩ 0 1) = some none ∧
    persistentElection fullPersistent (.cta ⟨0,[1]⟩) = none := by
  exact ⟨by rfl', by rfl', by rfl'⟩
end D4
end VeriTile.Bench.MoE""")
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "D4Repaired.lean"
        probe.write_text("\n".join(parts) + "\n")
        subprocess.run(["lake", "env", "lean", str(probe)], cwd=ROOT, check=True)
    print("D4 fixed producers: default-A14 refusals (both producers) and E5 persistent lane 0/1/CTA verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whole", action="store_true", help="also compile all six complete kernel quotations")
    parser.add_argument("--repair-controls", action="store_true")
    args = parser.parse_args()
    raw = (HERE / FILE).read_bytes().split(b"\n", 3)[3]
    assert hashlib.sha256(raw).hexdigest() == "85002be7b57a4f26bc0910599621902f9e9c5b9782e63588474e1092be7214a1"
    source = raw.decode()
    utils_raw = (HERE / UTILS_FILE).read_bytes().split(b"\n", 3)[3]
    assert hashlib.sha256(utils_raw).hexdigest() == UTILS_SHA256
    utils_source = utils_raw.decode()
    fixed = (HERE / "moe_reduce_rs_fixed.py").read_text().split("\n", 3)[3]
    kernels = check(source, fixed, (HERE / "Kernels.lean").read_text(), utils_source=utils_source)
    print("7 roots, 20 synchronization/token sites, 6 synchronization excerpts, 6 swizzle statements (docstring omitted), and both producer pointer signatures match.")
    print("Complete a2a consumer body and signature match the pin; 6 single-edit controls rejected.")
    print("Both reduce_topk_non_tma_kernel specializations (no-bias and bias) and signatures match moe_utils.py; 6 single-edit controls rejected.")
    print("Fixed ring last-arriver libshmem_device.fence() placement matches AST check; 3 reverse controls rejected.")
    if args.repair_controls:
        check_repair_controls(fixed)
    if args.whole:
        for name, fn in kernels.items():
            if name != "swizzle_2d_by_group_n":
                print(name, probe_whole(fn, source), flush=True)


if __name__ == "__main__":
    main()
