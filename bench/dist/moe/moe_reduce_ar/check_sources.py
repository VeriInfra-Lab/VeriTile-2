"""Check pinned D5 (moe_reduce_ar) JIT roots, sync slices, host ABI, and verbatim frontend diagnostics."""
import ast
import copy
import difflib
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import textwrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.jit_correspondence import check as check_jit, check_statement_function

FILE = "moe_reduce_ar.py"
FIXED_FILE = "moe_reduce_ar_fixed.py"
SOURCE_SHA256 = "7f13c73770968970f8a318148e5c141787fd3518dfdf78bb009a29c996f95f18"

SLICES = {
    "nonPersistentPublish": (395, 401),
    "persistentPublish": (476, 482),
    "arReady": (591, 594),
    "arPublishWaitBarrier": (616, 624),
}

SYNC_CALLS = {
    "atomic_add", "st", "ld", "__syncthreads",
    "dl.wait", "dl.consume_token", "dl.symm_at",
    "barrier_on_this_grid", "barrier_all_intra_node_atomic_cas_block",
    "libshmem_device.signal_wait_until", "libshmem_device.signal_op",
}

EXPECTED_SYNC = {
    "swizzle_2d_by_group_n": (),
    "moe_grouped_gemm_kernel": (),
    "moe_grouped_gemm_persistent_kernel": (),
    "moe_gather_ar_grouped_gemm_kernel": (396, 398, 400),
    "moe_gather_ar_grouped_gemm_persistent_kernel": (477, 479, 481),
    "reduce_topk_allreduce_kernel": (591, 593, 594, 617, 620, 621, 624, 639),
}

GEMM_POINTERS = [
    ["A_ptr", "bf16"], ["B_ptr", "bf16"], ["C_ptr", "bf16"], ["A_scale_ptr", "fp32"],
    ["gather_index_ptr", "i32"], ["expert_index_ptr", "i32"], ["M_ptr", "i32"],
]
GEMM_SCALARS = [
    ["N", "integer"], ["K", "integer"], ["E", "integer"],
    ["stride_am", "integer"], ["stride_ak", "integer"],
    ["stride_be", "integer"], ["stride_bk", "integer"], ["stride_bn", "integer"],
    ["stride_cm", "integer"], ["stride_cn", "integer"],
]
GEMM_CONSTEXPR = ["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_N"]

COMPLETE_SPECS = [
    ("moe_grouped_gemm_kernel", "gemmSignature", dict(
        pointers=GEMM_POINTERS, scalars=GEMM_SCALARS, constexpr=GEMM_CONSTEXPR)),
    ("moe_grouped_gemm_persistent_kernel", "gemmPersistentSignature", dict(
        pointers=GEMM_POINTERS, scalars=GEMM_SCALARS, constexpr=GEMM_CONSTEXPR + ["NUM_SMS"])),
    ("moe_gather_ar_grouped_gemm_kernel", "gatherArGemmSignature", dict(
        pointers=GEMM_POINTERS + [["counter_ptr", "i32"], ["barrier_ptr", "i32"]],
        scalars=GEMM_SCALARS, constexpr=GEMM_CONSTEXPR)),
    ("moe_gather_ar_grouped_gemm_persistent_kernel", "gatherArGemmPersistentSignature", dict(
        pointers=GEMM_POINTERS + [["counter_ptr", "i32"], ["barrier_ptr", "i32"]],
        scalars=GEMM_SCALARS, constexpr=GEMM_CONSTEXPR + ["NUM_SMS"])),
    ("reduce_topk_allreduce_kernel", "reduceTopkAllreduceSignature", dict(
        pointers=[
            ["grouped_gemm_out_ptr", "bf16"], ["symm_reduce_buffer", "bf16"],
            ["symm_output_buffer", "bf16"], ["gemm_done_flag_ptr", "i32"],
            ["topk_done_ptr", "i64"], ["grid_barrier_ptr", "i32"],
        ],
        scalars=[
            ["ntokens", "integer"], ["N", "integer"], ["stride_m", "integer"],
            ["stride_n", "integer"], ["rank", "integer"], ["num_ranks", "integer"],
            ["N_CHUNKS", "integer"],
        ],
        constexpr=["TOPK", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "use_cooperative"])),
]

EXPECTED_DIAGNOSTICS = [
    "<input>:18:29: expected distributedCallExpr, extraCallExpr or profilerCallExpr",
    "tl.cdiv lhs: dtype mismatch",
    "<input>:20:29: expected distributedCallExpr, extraCallExpr or profilerCallExpr",
    "TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form",
    "<input>:48:58: expected tritonDType",
]


def nodes(text):
    return [ast.dump(x) for x in ast.parse(textwrap.dedent(text)).body]


def parse_roots(source):
    return {
        f.name: f
        for f in ast.parse(source).body
        if isinstance(f, ast.FunctionDef)
        and any(
            ast.unparse(d.func if isinstance(d, ast.Call) else d) in {"triton.jit", "triton_dist.jit"}
            for d in f.decorator_list
        )
    }


def check_host_abi_and_order(source, lean):
    tree = ast.parse(source)
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    classes = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
    post_init, = [
        f for f in classes["MoEReduceARContext"].body
        if isinstance(f, ast.FunctionDef) and f.name == "__post_init__"
    ]

    # Trace context allocations from MoEReduceARContext.__post_init__.
    allocs = {}
    for stmt in post_init.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Attribute):
            tgt = ast.unparse(stmt.targets[0])
            if tgt.startswith("self.") and isinstance(stmt.value, ast.Call):
                callee = ast.unparse(stmt.value.func)
                if callee == "torch.zeros":
                    dtype = next(ast.unparse(kw.value) for kw in stmt.value.keywords if kw.arg == "dtype")
                    allocs["ctx." + tgt.removeprefix("self.")] = (callee, dtype)
                elif callee == "nvshmem_create_tensor":
                    allocs["ctx." + tgt.removeprefix("self.")] = (callee, ast.unparse(stmt.value.args[1]))

    assert allocs["ctx.gemm_counter"] == ("torch.zeros", "torch.int32"), allocs
    assert allocs["ctx.gemm_done_flag"] == ("torch.zeros", "torch.int32"), allocs
    assert allocs["ctx.grid_barrier"] == ("torch.zeros", "torch.int32"), allocs
    assert allocs["ctx.topk_done_flag"] == ("nvshmem_create_tensor", "NVSHMEM_SIGNAL_DTYPE"), allocs
    assert allocs["ctx.symm_reduce_buffer"] == ("nvshmem_create_tensor", "self.dtype"), allocs
    assert allocs["ctx.symm_output_buffer"] == ("nvshmem_create_tensor", "self.dtype"), allocs

    def call_bindings(caller, callee, kernel=False):
        def matches(call):
            fn = call.func
            if kernel:
                if not isinstance(fn, ast.Subscript):
                    return False
                fn = fn.value
            return isinstance(fn, ast.Name) and fn.id == callee.name

        call, = [n for n in ast.walk(caller) if isinstance(n, ast.Call) and matches(n)]
        bound = {formal.arg: ast.unparse(actual) for formal, actual in zip(callee.args.args, call.args)}
        for kw in call.keywords:
            if kw.arg is not None:
                bound[kw.arg] = ast.unparse(kw.value)
        return call, bound

    run_fn = functions["run_moe_reduce_ar"]
    wrapper = functions["moe_gather_ar_grouped_gemm"]
    _, host_prod = call_bindings(run_fn, wrapper)

    # Check producerPublishSig and gatherArGemmSignature pointer types against traced host allocations.
    for sig_header in ("def producerPublishSig : CallSignature where", "def gatherArGemmSignature : CallSignature where"):
        sig_block = lean.split(sig_header, 1)[1].split("scalars :=", 1)[0]
        declared_prod = [
            (n, d) for n, d in re.findall(r'\("([^"]+)", \.(\w+)\)', sig_block)
            if n in ("counter_ptr", "barrier_ptr")
        ]
        assert [n for n, _ in declared_prod] == ["counter_ptr", "barrier_ptr"], (sig_header, declared_prod)
        for kname in ("moe_gather_ar_grouped_gemm_kernel", "moe_gather_ar_grouped_gemm_persistent_kernel"):
            _, kbound = call_bindings(wrapper, functions[kname], kernel=True)
            for pname, pdtype in declared_prod:
                ctx_field = host_prod[kbound[pname]]
                assert allocs[ctx_field] == ("torch.zeros", "torch.int32") and pdtype == "i32", (
                    sig_header, kname, pname, pdtype, ctx_field, allocs.get(ctx_field)
                )

    # Check consumer launch bindings and pointer types.
    ar_call, ar_bound = call_bindings(run_fn, functions["reduce_topk_allreduce_kernel"], kernel=True)
    assert ast.unparse(ar_call.func.slice) == "(NUM_COMM_SM,)", ast.unparse(ar_call.func.slice)
    assert ar_bound["use_cooperative"] == "True", ar_bound
    assert any(kw.arg is None and ast.unparse(kw.value) == "launch_cooperative_grid_options()"
               for kw in ar_call.keywords), "missing launch_cooperative_grid_options()"
    assert ar_bound["gemm_done_flag_ptr"] == "ctx.gemm_done_flag"
    assert ar_bound["topk_done_ptr"] == "ctx.topk_done_flag"
    assert ar_bound["grid_barrier_ptr"] == "ctx.grid_barrier"
    assert ar_bound["symm_reduce_buffer"] == "ctx.symm_reduce_buffer"
    assert ar_bound["symm_output_buffer"] == "ctx.symm_output_buffer"

    ready_sig = lean.split("def arReadySig : CallSignature where", 1)[1].split("scalars :=", 1)[0]
    declared_ready = re.findall(r'\("([^"]+)", \.(\w+)\)', ready_sig)
    assert declared_ready == [
        ("gemm_done_flag_ptr", "i32"), ("grouped_gemm_out_ptr", "bf16"), ("symm_reduce_buffer", "bf16")
    ], declared_ready

    sync_sig = lean.split("def arSyncSig : CallSignature where", 1)[1].split("scalars :=", 1)[0]
    declared_sync = re.findall(r'\("([^"]+)", \.(\w+)\)', sync_sig)
    assert declared_sync == [("topk_done_ptr", "i64"), ("grid_barrier_ptr", "i32")], declared_sync

    # Check host reset / barrier / stream-wait / launch ordering in run_moe_reduce_ar.
    def stmt_index(pred):
        hits = [i for i, s in enumerate(run_fn.body) if pred(s)]
        assert len(hits) == 1, f"expected 1 matching host statement, got {hits}"
        return hits[0]

    def is_call(name):
        return lambda s: isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and ast.unparse(s.value.func) == name

    idx_c = stmt_index(is_call("ctx.gemm_counter.zero_"))
    idx_f = stmt_index(is_call("ctx.gemm_done_flag.zero_"))
    idx_t = stmt_index(is_call("ctx.topk_done_flag.zero_"))
    idx_bar = [i for i, s in enumerate(run_fn.body) if is_call("nvshmem_barrier_all_on_stream")(s)]
    assert len(idx_bar) == 2, idx_bar
    idx_wait_red = stmt_index(is_call("ctx.reduce_stream.wait_stream"))
    idx_gemm = stmt_index(is_call("moe_gather_ar_grouped_gemm"))
    idx_with = stmt_index(lambda s: isinstance(s, ast.With) and "reduce_topk_allreduce_kernel" in ast.unparse(s))
    idx_join = stmt_index(is_call("ctx.compute_stream.wait_stream"))
    assert max(idx_c, idx_f, idx_t) < idx_bar[0] < idx_wait_red < idx_gemm < idx_with < idx_join < idx_bar[1]
    assert any(
        isinstance(s, ast.Assign) and ast.unparse(s) == "NUM_COMM_SM = 32"
        for s in run_fn.body
    ), "expected NUM_COMM_SM = 32"


def check_all(source, lean, fixture, run_lean=True):
    kernels = parse_roots(source)
    if set(kernels.keys()) != set(EXPECTED_SYNC.keys()):
        raise ValueError(f"JIT roots mismatch: {sorted(kernels.keys())}")
    for name, fn in kernels.items():
        seen = tuple(sorted(
            n.lineno for n in ast.walk(fn)
            if isinstance(n, ast.Call) and ast.unparse(n.func) in SYNC_CALLS
        ))
        if seen != EXPECTED_SYNC[name]:
            raise ValueError(f"sync sites mismatch for {name}: got {seen}, expected {EXPECTED_SYNC[name]}")

    # Check all 4 synchronization slices in Kernels.lean against pinned lines.
    lines = source.splitlines()
    for name, (start, stop) in SLICES.items():
        body = lean.split(f"def {name} ", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
        if nodes(body) != nodes("\n".join(lines[start - 1 : stop])):
            raise ValueError(f"synchronization slice {name} differs from pinned lines {start}-{stop}")

    # Check compiled reduceTopkAllreduceBody in Kernels.lean against pinned
    # reduce_topk_allreduce_kernel (modulo only the two host-fixed specializations:
    # dtype=symm_reduce_buffer.dtype.element_ty -> dtype=tl.bfloat16 at pin line 637,
    # and use_cooperative=use_cooperative -> use_cooperative=True matching D5:687).
    ar_body_lean = lean.split("def reduceTopkAllreduceBody", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
    ar_src_fn = kernels["reduce_topk_allreduce_kernel"]
    ar_src_text = textwrap.dedent("\n".join(lines[ar_src_fn.body[0].lineno - 1 : ar_src_fn.end_lineno]))
    if "dtype=symm_reduce_buffer.dtype.element_ty" not in ar_src_text:
        raise ValueError("expected dtype=symm_reduce_buffer.dtype.element_ty in reduce_topk_allreduce_kernel")
    if "use_cooperative=use_cooperative" not in ar_src_text:
        raise ValueError("expected use_cooperative=use_cooperative in reduce_topk_allreduce_kernel")
    ar_src_spec = ar_src_text.replace(
        "dtype=symm_reduce_buffer.dtype.element_ty", "dtype=tl.bfloat16", 1
    ).replace(
        "use_cooperative=use_cooperative", "use_cooperative=True", 1
    )
    if nodes(ar_body_lean) != nodes(ar_src_spec):
        raise ValueError("reduceTopkAllreduceBody in Kernels.lean differs from pinned reduce_topk_allreduce_kernel beyond the two documented specializations")

    # Check swizzle helper against shared SourceHelpers.swizzleN (omitting only the docstring).
    if "abbrev swizzle_2d_by_group_n := VeriTile.Dist.Frontend.TritonExt.SourceHelpers.swizzleN\n" not in lean:
        raise ValueError("Kernels.lean must bind swizzle_2d_by_group_n to SourceHelpers.swizzleN")
    helper = (ROOT / "VeriTile/Dist/Frontend/TritonExt/SourceHelpers.lean").read_text()
    fn = copy.deepcopy(kernels["swizzle_2d_by_group_n"])
    if ast.get_docstring(fn, clean=False) is None:
        raise ValueError("expected leading docstring on swizzle_2d_by_group_n")
    del fn.body[0]
    decl, = re.findall(r"^def swizzleN\b.*?^\}", helper, re.MULTILINE | re.DOTALL)
    swizzle_match = check_statement_function(ast.unparse(fn), decl, fn.name, "swizzleN")
    if swizzle_match["statements"] != 6:
        raise ValueError(f"unexpected swizzle statement count: {swizzle_match}")

    # Check host allocations, ABI, and stream ordering.
    check_host_abi_and_order(source, lean)

    # Check all 5 complete verbatim bodies and signatures in SourceCases.lean.in.
    stmt_counts = {}
    for name, sig_name, contract in COMPLETE_SPECS:
        res = check_jit(source, fixture, name, name, sig_name, contract)
        if res["status"] != "PASS" or res["mode"] != "pasted_body":
            raise ValueError(f"complete verbatim check failed for {name}: {res}")
        stmt_counts[name] = res["statements"]

    # Probe SourceCases.lean.in against Lean to pin exact frontend diagnostics.
    if run_lean:
        probe = subprocess.run(
            ["lake", "env", "lean", "--stdin"], input=fixture, text=True,
            capture_output=True, cwd=ROOT, check=False,
        )
        errors = [
            line.split("error: ", 1)[1]
            for line in (probe.stdout + probe.stderr).splitlines()
            if "error: " in line
        ]
        if probe.returncode != 1 or errors != EXPECTED_DIAGNOSTICS:
            raise ValueError(f"unexpected SourceCases diagnostics: rc={probe.returncode}, errors={errors}")

    return stmt_counts


def check_repaired(source, fixed_source, counter_lean, consumer_lean):
    orig_lines = source.splitlines()
    fixed_lines = fixed_source.splitlines()

    # 1. Exact minimal diff between moe_reduce_ar.py and moe_reduce_ar_fixed.py (body after 3-line header).
    sm = difflib.SequenceMatcher(None, orig_lines, fixed_lines)
    changes = [
        (tag, i1, i2, j1, j2, orig_lines[i1:i2], fixed_lines[j1:j2])
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
    ]
    expected_changes = [
        (
            "replace", 397, 398, 397, 398,
            ['        count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")'],
            ['        count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")'],
        ),
        (
            "replace", 478, 479, 478, 479,
            ['            count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")'],
            ['            count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")'],
        ),
        (
            "insert", 615, 615, 615, 616,
            [],
            ['        barrier_on_this_grid(grid_barrier_ptr, use_cooperative=use_cooperative)'],
        ),
    ]
    if changes != expected_changes:
        raise ValueError(f"moe_reduce_ar_fixed.py diff from pinned source is not the exact 3-line repair: {changes}")

    # 2. Verbatim correspondence between moe_reduce_ar_fixed.py's repaired reduce_topk_allreduce_kernel
    #    and reduceTopkAllreduceFixedBody in Proofs/RepairedSourceConsumer.lean (modulo only
    #    dtype=tl.bfloat16 and both use_cooperative=True specializations).
    fixed_kernels = parse_roots(fixed_source)
    ar_fixed_fn = fixed_kernels["reduce_topk_allreduce_kernel"]
    ar_fixed_src = textwrap.dedent("\n".join(fixed_lines[ar_fixed_fn.body[0].lineno - 1 : ar_fixed_fn.end_lineno]))
    if ar_fixed_src.count("dtype=symm_reduce_buffer.dtype.element_ty") != 1:
        raise ValueError("expected 1 dtype=symm_reduce_buffer.dtype.element_ty in fixed reduce_topk_allreduce_kernel")
    if ar_fixed_src.count("use_cooperative=use_cooperative") != 2:
        raise ValueError("expected 2 use_cooperative=use_cooperative calls (pre-publish and post-poll) in fixed reduce_topk_allreduce_kernel")
    ar_fixed_spec = ar_fixed_src.replace(
        "dtype=symm_reduce_buffer.dtype.element_ty", "dtype=tl.bfloat16", 1
    ).replace(
        "use_cooperative=use_cooperative", "use_cooperative=True", 2
    )
    ar_fixed_lean = consumer_lean.split("def reduceTopkAllreduceFixedBody", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
    if nodes(ar_fixed_lean) != nodes(ar_fixed_spec):
        raise ValueError("reduceTopkAllreduceFixedBody in Proofs/RepairedSourceConsumer.lean differs from moe_reduce_ar_fixed.py beyond the documented specializations")

    # 3. Verbatim correspondence between moe_reduce_ar_fixed.py's repaired elected-thread
    #    acq_rel producer bodies (lines 398-401 and 479-482 after header, i.e. file lines 401-404 and 482-485)
    #    and Proofs/CounterRepair.lean.
    for lean_def, (start, stop) in (("nonPersistentElected", (398, 401)), ("persistentElected", (479, 482))):
        lean_body = counter_lean.split(f"def {lean_def} ", 1)[1].split("in triton {", 1)[1].split("\n}", 1)[0]
        py_slice = "\n".join(fixed_lines[start - 1 : stop])
        if 'semantic="acq_rel"' not in py_slice:
            raise ValueError(f"expected semantic=\"acq_rel\" in fixed {lean_def} slice")
        if nodes(lean_body) != nodes(py_slice):
            raise ValueError(f"{lean_def} in Proofs/CounterRepair.lean differs from moe_reduce_ar_fixed.py lines {start}-{stop}")


def rejects(label, fn):
    try:
        fn()
    except (AssertionError, ValueError, KeyError, IndexError):
        return
    raise AssertionError(f"negative control {label!r} unexpectedly passed")


def run_negative_controls(source, lean, fixture):
    # 1. Mutated sync slice in Kernels.lean.
    rejects("mutated-slice", lambda: check_all(
        source, lean.replace('scope="sys", semantic="release"', 'scope="gpu", semantic="release"', 1),
        fixture, run_lean=False))
    # 2. Mutated sync call site in moe_reduce_ar.py.
    rejects("mutated-sync-site", lambda: check_all(
        source.replace('barrier_on_this_grid(grid_barrier_ptr, use_cooperative=use_cooperative)', 'pass', 1),
        lean, fixture, run_lean=False))
    # 3. Mutated producer pointer dtype in Kernels.lean.
    rejects("mutated-producer-dtype", lambda: check_all(
        source, lean.replace('("counter_ptr", .i32)', '("counter_ptr", .i64)', 1),
        fixture, run_lean=False))
    # 4. Mutated verbatim body in SourceCases.lean.in.
    rejects("mutated-verbatim-body", lambda: check_all(
        source, lean, fixture.replace('final_vals += peer_vals', 'final_vals -= peer_vals', 1),
        run_lean=False))
    # 5. Mutated host reset/wait ordering in run_moe_reduce_ar.
    rejects("mutated-host-order", lambda: check_all(
        source.replace(
            "    ctx.topk_done_flag.zero_()\n    nvshmem_barrier_all_on_stream(ctx.compute_stream)\n    ctx.reduce_stream.wait_stream(ctx.compute_stream)\n",
            "    nvshmem_barrier_all_on_stream(ctx.compute_stream)\n    ctx.reduce_stream.wait_stream(ctx.compute_stream)\n    ctx.topk_done_flag.zero_()\n",
            1,
        ),
        lean, fixture, run_lean=False))
    # 6. Mutated compiled reduceTopkAllreduceBody in Kernels.lean.
    rejects("mutated-compiled-ar-body", lambda: check_all(
        source, lean.replace("final_vals += peer_vals", "final_vals -= peer_vals", 1),
        fixture, run_lean=False))


def run_repaired_negative_controls(source, fixed_source, counter_lean, consumer_lean):
    def must_replace(text, old, new):
        out = text.replace(old, new, 1)
        assert out != text, f"mutation target not found: {old!r}"
        return out

    # 7. Dropping the inserted pre-publish grid barrier in moe_reduce_ar_fixed.py.
    rejects("mutated-fixed-drop-pre-barrier-py", lambda: check_repaired(
        source,
        must_replace(fixed_source, "        barrier_on_this_grid(grid_barrier_ptr, use_cooperative=use_cooperative)\n", ""),
        counter_lean, consumer_lean))
    # 8. Reverting non-persistent producer acq_rel -> release in moe_reduce_ar_fixed.py.
    rejects("mutated-fixed-revert-acqrel-np-py", lambda: check_repaired(
        source,
        must_replace(fixed_source, 'semantic="acq_rel"', 'semantic="release"'),
        counter_lean, consumer_lean))
    # 9. Reverting persistent producer acq_rel -> release in moe_reduce_ar_fixed.py.
    first_idx = fixed_source.index('semantic="acq_rel"')
    second_idx = fixed_source.index('semantic="acq_rel"', first_idx + 1)
    reverted_second = fixed_source[:second_idx] + 'semantic="release"' + fixed_source[second_idx + len('semantic="acq_rel"'):]
    assert reverted_second != fixed_source
    rejects("mutated-fixed-revert-acqrel-p-py", lambda: check_repaired(
        source, reverted_second, counter_lean, consumer_lean))
    # 10. Dropping the pre-publish grid barrier in Proofs/RepairedSourceConsumer.lean.
    rejects("mutated-fixed-drop-pre-barrier-lean", lambda: check_repaired(
        source, fixed_source, counter_lean,
        must_replace(consumer_lean, "      barrier_on_this_grid(grid_barrier_ptr, use_cooperative=True)\n", "")))
    # 11. Reverting acq_rel -> release in Proofs/CounterRepair.lean.
    rejects("mutated-fixed-revert-acqrel-lean", lambda: check_repaired(
        source, fixed_source,
        must_replace(
            counter_lean,
            'count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")',
            'count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")',
        ),
        consumer_lean))


def main():
    raw = (HERE / FILE).read_bytes().split(b"\n", 3)[3]
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("vendored moe_reduce_ar.py differs from pinned SHA-256")
    source = raw.decode()
    fixed_source = (HERE / FIXED_FILE).read_bytes().split(b"\n", 3)[3].decode()
    lean = (HERE / "Kernels.lean").read_text()
    fixture = (HERE / "SourceCases.lean.in").read_text()
    counter_lean = (HERE / "Proofs" / "CounterRepair.lean").read_text()
    consumer_lean = (HERE / "Proofs" / "RepairedSourceConsumer.lean").read_text()
    stmt_counts = check_all(source, lean, fixture, run_lean=True)
    check_repaired(source, fixed_source, counter_lean, consumer_lean)
    run_negative_controls(source, lean, fixture)
    run_repaired_negative_controls(source, fixed_source, counter_lean, consumer_lean)
    total_sync = sum(len(v) for v in EXPECTED_SYNC.values())
    print(
        f"D5 moe_reduce_ar: 6 JIT roots, {total_sync} sync/token/symm_at sites, "
        f"4 compiled slices, 1 compiled complete consumer body (reduceTopkAllreduceBody), "
        f"1 repaired listing (moe_reduce_ar_fixed.py, exact 3-line diff) + 2 repaired elected producer bodies "
        f"+ 1 repaired compiled consumer body (reduceTopkAllreduceFixedBody), "
        f"6 swizzle statements (docstring omitted), "
        f"5 complete verbatim bodies ({sum(stmt_counts.values())} top-level statements), "
        f"host ABI/order, 5 exact frontend diagnostics, and 11 rejection controls verified."
    )


if __name__ == "__main__":
    main()
