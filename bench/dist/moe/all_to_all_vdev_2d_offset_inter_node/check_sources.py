"""Compare the pinned inter-node MoE source and launch ABI without importing GPU code."""

import ast
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from scripts.bench.jit_correspondence import check, check_source_procedure, quotation

KERNEL = "all_to_all_v_2d_inter_node_kernel"
SOURCE_SHA256 = "d66f08375db9bc2fcf109c118c9820fb68d0279a91cfb907616ca0c6b2ff7d4b"
SIGNATURE = {
    "pointers": [
        ["profiler_buf", "u64"],
        ["in_splits_offsets", "i32"], ["trans_in_splits_offsets", "i32"],
        ["recv_splits_offsets", "i32"], ["out_splits_offsets", "i32"],
        ["per_node_offsets", "i32"], ["local_store_offset", "i32"],
        ["partial_sum_ptr", "i32"], ["send_recv_num_tokens", "i32"],
        ["signal_pad", "i64"], ["grid_barrier_signal", "i64"],
        ["input", "payloadType"], ["output", "payloadType"], ["transfer_buffer", "payloadType"],
    ],
    "scalars": [["stage", "integer"]],
    "constexpr": [
        "total_stages", "max_num_token", "sig_pad_len", "rank_in_row", "token_len_elem",
        "local_world_size", "num_expert_per_rank", "launch_cooperative_grid", "has_input_off",
        "profiling", "num_warps", "MAJOR_ALIGN", "COPY_BLOCK_SIZE",
    ],
    "dtype_parameters": ["payloadType"],
    "dtype_parameter_types": {"payloadType": "SourceDType"},
}
DEFAULTS = [
    ("launch_cooperative_grid", "False"),
    ("has_input_off", "False"),
    ("profiling", "False"),
    ("num_warps", "32"),
    ("MAJOR_ALIGN", "1"),
    ("COPY_BLOCK_SIZE", "1"),
]
LAUNCH_BINDINGS = [
    ("profiler_buf", "ctx.profile_buf"),
    ("in_splits_offsets", "ctx.in_splits_offsets"),
    ("trans_in_splits_offsets", "ctx.trans_in_splits_offsets"),
    ("recv_splits_offsets", "ctx.recv_splits_offsets"),
    ("out_splits_offsets", "ctx.out_splits_offsets"),
    ("per_node_offsets", "ctx.per_node_offsets"),
    ("local_store_offset", "ctx.local_store_offset"),
    ("partial_sum_ptr", "ctx.partial_sum_buf"),
    ("send_recv_num_tokens", "ctx.num_send_recv_tokens"),
    ("stage", "current_stage"),
    ("total_stages", "ctx.total_stages"),
    ("signal_pad", "ctx.signal_buf"),
    ("grid_barrier_signal", "ctx.grid_barrier"),
    ("input", "ctx.send_data"),
    ("transfer_buffer", "ctx.transfer_buffer"),
    ("output", "output"),
    ("max_num_token", "ctx.max_recv_tokens_per_rank"),
    ("sig_pad_len", "ctx.signal_pad_len"),
    ("rank_in_row", "rank_in_row"),
    ("token_len_elem", "ctx.token_len_elem"),
    ("local_world_size", "ctx.local_world_size"),
    ("num_expert_per_rank", "ctx.ne"),
    (None, "launch_cooperative_grid_options()"),
    ("has_input_off", "has_input_offset"),
    ("profiling", "profiling"),
    ("num_warps", "32"),
    ("MAJOR_ALIGN", "major_align"),
    ("COPY_BLOCK_SIZE", "copy_block_size"),
]


def check_launch(source, lean):
    functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    kernel = functions[KERNEL]
    names = [arg.arg for arg in kernel.args.args]
    defaults = [(name, ast.unparse(value))
                for name, value in zip(names[-len(DEFAULTS):], kernel.args.defaults)]
    if defaults != DEFAULTS or len(kernel.args.defaults) != len(DEFAULTS):
        raise ValueError("kernel defaults differ from the pinned ABI")
    if [ast.unparse(node) for node in kernel.decorator_list] != ["triton_dist.jit(do_not_specialize=['stage'])"]:
        raise ValueError("stage must remain a non-specialized runtime parameter")

    header, _ = quotation(lean, KERNEL, raw_python=True)
    lean_args = [(name, dtype) for group, dtype in re.findall(r"\(([\w\s]+?)\s*:\s*(\w+)\)", header)
                 for name in group.split()]
    binder_types = {name: "RegionName" for name, _ in SIGNATURE["pointers"]}
    binder_types.update({name: "Nat" for name in SIGNATURE["constexpr"]})
    for name in ("rank_in_row", "launch_cooperative_grid", "has_input_off", "profiling"):
        binder_types[name] = "Bool"
    binder_types["stage"] = "Int"
    expected_args = [("payloadType", "SourceDType"), *((name, binder_types[name]) for name in names)]
    if lean_args != expected_args:
        raise ValueError("Lean kernel parameter order or type differs from the pinned ABI")
    constexpr = [arg.arg for arg in kernel.args.args
                 if arg.annotation is not None and ast.unparse(arg.annotation) == "tl.constexpr"]
    if constexpr != SIGNATURE["constexpr"]:
        raise ValueError("constexpr order differs from the pinned definition")

    host = functions["all_to_all_v_offset_op"]
    launches = [node for node in ast.walk(host) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Subscript) and ast.unparse(node.func.value) == KERNEL]
    if len(launches) != 1 or launches[0].args or ast.unparse(launches[0].func.slice) != "grid":
        raise ValueError("expected one launch on the host grid with named bindings")
    bindings = [(kw.arg, ast.unparse(kw.value)) for kw in launches[0].keywords]
    if bindings != LAUNCH_BINDINGS:
        raise ValueError("launch operands differ from the pinned host bindings")
    passed = [name if name is not None else "launch_cooperative_grid" for name, _ in bindings]
    if len(passed) != len(set(passed)) or set(passed) != set(names):
        raise ValueError("launch keywords do not cover the kernel ABI")

    launch_index = next(index for index, stmt in enumerate(host.body)
                        if isinstance(stmt, ast.Expr) and stmt.value is launches[0])
    setup = [ast.unparse(node) for node in host.body[launch_index - 5:launch_index]]
    if setup != [
        "num_sms = min(ctx.ne, ctx.nsplits // 32)",
        "grid = (num_sms,) if grid_size is None else (grid_size,)",
        "copy_block_size = 1024 * 32 // input.element_size()",
        "copy_block_size = 1 << copy_block_size.bit_length() - 1",
        "current_stage = ctx.get_stage()",
    ]:
        raise ValueError("host grid, copy-block size or stage setup changed")


def check_diagnostics(fixture):
    probe = subprocess.run(
        ["lake", "env", "lean", "--stdin"], input=fixture, text=True,
        capture_output=True, cwd=ROOT, check=False,
    )
    errors = [
        match.group(1) for line in (probe.stdout + probe.stderr).splitlines()
        if (match := re.search(r"\berror(?:\([^)]*\))?: (.*)", line))
    ]
    # #1097 normalizes the pinned Python SIMT suite. With the imported
    # Constexpr scope enabled, the next actual gap in this raw-source route is
    # the Python conditional positional argument of the second scan call
    # (D3:170). Pin the exact parser error, not arbitrary failure.
    expected = "<input>:49:159: expected ')'"
    if probe.returncode != 1 or errors != [expected]:
        raise ValueError(f"unexpected full-source results: {probe.returncode}, {errors}")


# #185 P4: the repaired variant (route M6 (i), decision h (A)). Each entry is
# (id, pinned lines, original text, repaired text); the original text occurs
# exactly once in the pinned file and in the original quotation.
GRID = "    barrier_on_this_grid(grid_barrier_signal, launch_cooperative_grid)\n"
CAS = "        barrier_all_intra_node_atomic_cas_block(local_rank, rank, local_world_size, intra_barrier_signal)\n"
QUIET = "    libshmem_device.quiet()\n"
PUSH_TAIL = ('            membar(scope="gl")\n'
             "            __syncthreads()\n"
             "            libshmem_device.fence()\n")
META_WAIT = ('        while ld_acquire(exchange_meta_signal, "sys") != 2 * world_size:\n'
             "            pass\n")
READER_POLL = ("            if src_node != node_id:\n"
               "                remote_signal = dl.symm_at(per_node_data_signal, tgt_transfer_rank)\n"
               "                if thread_idx == 0:\n"
               '                    while ld_acquire(remote_signal + src_node, "sys") < num_push_pids:\n'
               "                        pass\n"
               "                __syncthreads()\n"
               "\n")
REPAIRS = [
    # C1: issuer quiet before the first grid rendezvous (M6 (i), every rendezvous).
    ("C1", "L178", GRID + '    membar(scope="gl")\n', QUIET + GRID + '    membar(scope="gl")\n'),
    # C2: every pushing thread completes its L215 NBI block puts before the L223
    # CTA barrier, so thread 0's L226 signal follows their delivery (fence finding, D1).
    ("C2", "L222-224", PUSH_TAIL, PUSH_TAIL.replace("            __syncthreads()\n",
                                                    "            libshmem_device.quiet()\n"
                                                    "            __syncthreads()\n")),
    # C3: SHMEM-family wait on the local metadata word (A3/W1 conflict at L236).
    ("C3", "L236-237", META_WAIT,
     "        libshmem_device.signal_wait_until(exchange_meta_signal, libshmem_device.NVSHMEM_CMP_EQ, 2 * world_size)\n"),
    # C4: the relay's CTA 0 waits on its own per-node data words before the
    # intra-node barrier; NVSHMEM waits take a local address, so the reader's
    # peer-word poll at L291 cannot become one in place.
    ("C4", "L272", CAS,
     "        for relay_src_node in range(nnodes):\n"
     "            libshmem_device.signal_wait_until(per_node_data_signal + relay_src_node, "
     "libshmem_device.NVSHMEM_CMP_GE, num_pid - 1)\n" + CAS),
    # C5: issuer quiet before the second grid rendezvous.
    ("C5", "L273", GRID + '    membar(scope="sys")\n', QUIET + GRID + '    membar(scope="sys")\n'),
    # C6: the reader's plain peer-word poll goes; C4 + L272 + L273 order the pull.
    ("C6", "L288-294", READER_POLL, ""),
    # C7: issuer quiet before the closing grid rendezvous.
    ("C7", "L308", GRID + "    if pid == 0:\n", QUIET + GRID + "    if pid == 0:\n"),
]
FIXED_CHANGES = ("patched against the pinned source; #185 repair route M6 (i): issuer quiet before the three "
                 "grid rendezvous and before the relay signal, SHMEM-family signal waits for the metadata word "
                 "and the relay's per-node data words, reader peer-word poll removed (C1-C7 in check_sources.py)")
FIXED_FIXTURE_CHANGES = "transcribed to Lean; complete repaired device body (C1-C7 in check_sources.py)"


def apply_repairs(text, skip=None):
    for name, _, old, new in REPAIRS:
        if name == skip:
            continue
        if text.count(old) != 1:
            raise ValueError(f"{name}: original text not found exactly once")
        text = text.replace(old, new, 1)
    return text


def split_header(text):
    lines = text.split("\n", 3)
    return lines[:3], lines[3]


def kernel_body(source):
    return next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == KERNEL).body


def is_call(stmt, name, *args):
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value.func) == name
            and (not args or [ast.unparse(a) for a in stmt.value.args] == list(args)))


def walk_calls(node, name):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and ast.unparse(n.func) == name]


def verify_repair_semantics(source):
    """Properties of the repaired kernel, independent of the REPAIRS table."""
    body = kernel_body(source)
    kernel = ast.Module(body=body, type_ignores=[])
    grids = [i for i, stmt in enumerate(body) if is_call(stmt, "barrier_on_this_grid")]
    if len(grids) != 3 or any(not is_call(body[i - 1], "libshmem_device.quiet") for i in grids):
        raise ValueError("each grid rendezvous must follow the issuer's quiet")  # C1, C5, C7
    # The original's only while loops are the two polls that C3 and C6 remove.
    if (walk_calls(kernel, "ld_acquire") or walk_calls(kernel, "dl.symm_at")
            or any(isinstance(n, ast.While) for n in ast.walk(kernel))):
        raise ValueError("a plain or peer-word poll remains")  # C3, C6
    signals = [n for n in ast.walk(kernel) if isinstance(n, ast.If) and ast.unparse(n.test) == "thread_idx == 0"
               and any(is_call(s, "libshmem_device.signal_op") for s in n.body)]
    if len(signals) != 1:
        raise ValueError("expected one relay signal")
    tail = next(node.body for node in ast.walk(kernel) if isinstance(getattr(node, "body", None), list)
                and signals[0] in node.body)
    k = tail.index(signals[0])
    quiets = [i for i, stmt in enumerate(tail[:k]) if is_call(stmt, "libshmem_device.quiet")]
    q = quiets[-1] if quiets else -1
    puts = [i for i, stmt in enumerate(tail[:k]) if walk_calls(stmt, "libshmem_device.putmem_nbi_block")]
    if (q < 0 or not puts or puts[-1] > q
            or not any(is_call(stmt, "__syncthreads") for stmt in tail[q + 1:k])):
        raise ValueError("the relay signal must follow every pushing thread's quiet and a CTA barrier")  # C2
    cta0 = [s for s in body if isinstance(s, ast.If) and ast.unparse(s.test) == "pid == 0"
            and any(is_call(t, "barrier_all_intra_node_atomic_cas_block") for t in s.body)]
    if len(cta0) != 1 or not is_call(cta0[0].body[0], "libshmem_device.signal_wait_until", "exchange_meta_signal",
                                     "libshmem_device.NVSHMEM_CMP_EQ", "2 * world_size"):
        raise ValueError("CTA 0 must first wait on the metadata word with a SHMEM-family wait")  # C3
    block = cta0[0].body
    cas = next(i for i, t in enumerate(block) if is_call(t, "barrier_all_intra_node_atomic_cas_block"))
    relay = block[cas - 1]
    if not (isinstance(relay, ast.For) and ast.unparse(relay.iter) == "range(nnodes)" and len(relay.body) == 1
            and is_call(relay.body[0], "libshmem_device.signal_wait_until",
                        f"per_node_data_signal + {ast.unparse(relay.target)}",
                        "libshmem_device.NVSHMEM_CMP_GE", "num_pid - 1")):
        raise ValueError("the relay must wait on every per-node data word before the intra-node barrier")  # C4
    # P8 source part: every use of the exchanged metadata, other than its
    # definitions and the exchange puts' remote destinations, follows the C3
    # wait in CTA 0 or the grid rendezvous after that block.
    metadata = {"recv_splits", "recv_offsets", "out_splits", "out_source_offset"}
    after = min(g for g in grids if g > body.index(cta0[0]))
    for stmt in body[:after]:
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) in metadata:
            continue
        remote = {id(n) for call in walk_calls(stmt, "libshmem_device.putmem_signal_nbi_warp")
                  for n in ast.walk(call.args[0])}
        scopes = [] if stmt is cta0[0] else [stmt]  # its first statement is the C3 wait
        used = {n.id for scope in scopes for n in ast.walk(scope)
                if isinstance(n, ast.Name) and id(n) not in remote} & metadata
        if used:
            raise ValueError(f"exchanged metadata used before the SHMEM-family wait: {sorted(used)}")


def verify_fixed(original, fixed, fixture, fixed_fixture, lean):
    header, body = split_header(fixed)
    pinned_header, pinned = split_header(original)
    if header != [pinned_header[0], pinned_header[1], f"# Changes: {FIXED_CHANGES}"]:
        raise ValueError("repaired source header differs")
    if body != apply_repairs(pinned):
        raise ValueError("repaired source differs from the listed repairs")
    fixture_header, fixture_body = split_header(fixture)
    if split_header(fixed_fixture) != ([*fixture_header[:2], f"-- Changes: {FIXED_FIXTURE_CHANGES}"],
                                       apply_repairs(fixture_body)):
        raise ValueError("repaired quotation differs from the listed repairs")
    verify_repair_semantics(body)
    check_launch(body, fixed_fixture)
    return check(body, lean + "\n" + fixed_fixture, KERNEL, KERNEL, "interNodeSignature", SIGNATURE)


def rejected(action, reason):
    try:
        action()
    except ValueError as error:
        return reason in str(error)
    return False


def repair_controls(original, fixed, fixture, fixed_fixture, lean):
    """One reverted-repair control per change, two review mutations, two for P8 and two for the pin."""
    pinned = split_header(original)[1]
    reasons = {"C1": "follow the issuer's quiet", "C2": "pushing thread's quiet", "C3": "poll remains",
               "C4": "per-node data word", "C5": "follow the issuer's quiet", "C6": "poll remains",
               "C7": "follow the issuer's quiet"}
    for name, *_ in REPAIRS:
        if not rejected(lambda: verify_repair_semantics(apply_repairs(pinned, skip=name)), reasons[name]):
            raise AssertionError(f"{name} reverted was accepted")
    body = split_header(fixed)[1]
    loop = "            for idx in range(pid - 1, splits_per_node, num_pid - 1):\n"
    pull = "            store_offset_val = ld(out_source_offset + split_id)\n"
    mutations = [
        # M1: C2's quiet moved before the push loop, so the puts are no longer completed before the signal.
        ("M1", body.replace('            membar(scope="gl")\n            libshmem_device.quiet()\n',
                            '            membar(scope="gl")\n', 1).replace(loop, "            libshmem_device.quiet()\n" + loop, 1),
         "pushing thread's quiet"),
        # M2: a plain acquire spin in the reader without ld_acquire or symm_at.
        ("M2", body.replace(pull, "            while ld(per_node_data_signal + src_node, scope='sys', semantic='acquire')"
                                  " < num_push_pids:\n                pass\n" + pull, 1), "poll remains"),
    ]
    for label, text, reason in mutations:
        if text == body or not rejected(lambda: verify_repair_semantics(text), reason):
            raise AssertionError(f"{label} was accepted")
    controls = [
        # P8: a CTA reads recv_splits before the first grid rendezvous.
        (GRID + '    membar(scope="gl")\n', "    recv_probe = ld(recv_splits)\n"),
        # P8: a pulling CTA reads recv_offsets before the second grid rendezvous.
        (GRID + '    membar(scope="sys")\n', "    recv_probe = ld(recv_offsets)\n"),
    ]
    for site, read in controls:
        text = body.replace(QUIET + site, read + QUIET + site, 1)
        if text == body or not rejected(lambda: verify_repair_semantics(text), "metadata used before"):
            raise AssertionError(f"P8 control accepted: {read.strip()}")
    stray = fixed.replace("num_push_pids = num_pid - 1", "num_push_pids = num_pid", 1)
    short = fixed_fixture.replace(QUIET + GRID + "    if pid == 0:\n", GRID + "    if pid == 0:\n", 1)
    if (stray == fixed or short == fixed_fixture
            or not rejected(lambda: verify_fixed(original, stray, fixture, fixed_fixture, lean), "listed repairs")
            or not rejected(lambda: verify_fixed(original, fixed, fixture, short, lean), "quotation differs")):
        raise AssertionError("unlisted source edit or incomplete quotation was accepted")
    return len(REPAIRS) + len(mutations) + len(controls) + 2


def main():
    vendored = (HERE / f"{HERE.name}.py").read_bytes().split(b"\n", 3)[3]
    if sha256(vendored).hexdigest() != SOURCE_SHA256:
        raise ValueError("vendored source differs from the pinned Python file")
    source = vendored.decode()
    lean = (HERE / "Kernels.lean").read_text()
    fixture = (HERE / "SourceCases.lean.in").read_text()
    check_launch(source, fixture)
    result = check(source, lean + "\n" + fixture, KERNEL, KERNEL, "interNodeSignature", SIGNATURE)
    check_diagnostics(fixture)

    helpers = ROOT / "VeriTile/Dist/Frontend/TritonExt/ProcedureHelpers.lean"
    transpose = check_source_procedure(source, helpers.read_text(), "transpose_kernel", "transpose", [])
    if "abbrev transposeSource := VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers.transpose\n" not in lean:
        raise ValueError("transposeSource no longer references the checked shared procedure")
    print(f"Inter-node MoE: {result['statements']} top-level kernel statements match the pin.")
    print(f"Transpose: {transpose['statements']} top-level statements match the shared source procedure.")
    print(f"Launch: {len(LAUNCH_BINDINGS)} bindings, parameter order, defaults and grid setup match.")
    print("Isolated Lean source probe: expected conditional scan-argument diagnostic.")

    original = (HERE / f"{HERE.name}.py").read_text()
    fixed = (HERE / f"{HERE.name}_fixed.py").read_text()
    fixed_fixture = (HERE / "SourceCasesFixed.lean.in").read_text()
    repaired = verify_fixed(original, fixed, fixture, fixed_fixture, lean)
    controls = repair_controls(original, fixed, fixture, fixed_fixture, lean)
    check_diagnostics(fixed_fixture)
    print(f"Repaired source: {len(REPAIRS)} listed repairs, {repaired['statements']} top-level statements match "
          f"the repaired quotation; launch ABI unchanged; quiet before every grid rendezvous and the relay signal, "
          f"SHMEM-family metadata and relay waits, metadata read only after the wait (P8).")
    print(f"Repair controls: {controls} rejected (each repair reverted, review mutations M1 and M2, "
          f"2 early metadata reads, an unlisted edit, a quotation without C7).")
    print("Repaired Lean probe: the same conditional scan-argument diagnostic precedes every repair site.")


if __name__ == "__main__":
    main()
