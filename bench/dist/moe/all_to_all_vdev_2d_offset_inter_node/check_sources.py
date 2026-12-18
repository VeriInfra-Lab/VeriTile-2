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


# Root form of the repaired quotation (D3 inventory rows 0 and 6, #1534; coordinator tier A,
# 2026-12-15): the two launch flags the host fixes are root lets instead of binders (the D2
# RepairedCw precedent), the launch premise nnodes > 0 (P1, accepted 2026-12-12) guards the
# kernel, and the declaration raises maxHeartbeats for the four specializations. check_launch
# accepts exactly these names as missing binders; any other parameter drift is still refused.
ROOT_LETS = [("launch_cooperative_grid", "Bool.true"), ("profiling", "Bool.false")]
ROOT_PREMISE = "launch_positive [nnodes]"
ROOT_FORM = [
    ("    (launch_cooperative_grid has_input_off profiling : Bool) (num_warps",
     "    (has_input_off : Bool) (num_warps"),
    ("    Body :=\n  with_checked_dist_procedures [\n",
     "    Body :=\n" + "".join(f"  let {name} : Bool := {value}\n" for name, value in ROOT_LETS)
     + "  with_checked_dist_procedures [\n"),
    ("      transpose_kernel := transposeBinding] in\n",
     f"      transpose_kernel := transposeBinding] {ROOT_PREMISE} in\n"),
]
ROOT_HEARTBEATS = "set_option maxHeartbeats 240000000 in\n"


def enable_root_form(fixture_body):
    for old, new in ROOT_FORM:
        if fixture_body.count(old) != 1:
            raise ValueError("root form: quotation text not found once")
        fixture_body = fixture_body.replace(old, new, 1)
    if fixture_body.count(READING3_DEF) != 1:
        raise ValueError("root form: kernel definition not found once in the quotation")
    return fixture_body.replace(READING3_DEF, ROOT_HEARTBEATS + READING3_DEF, 1)


def check_launch(source, lean, root_form=False):
    check_warp_count(source)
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
    lets = re.findall(r"\blet\s+(\w+)\s*:\s*Bool\s*:=\s*(\S+)\n", header)
    premises = re.findall(r"\blaunch_positive\s*\[[^\]]*\]", header)
    if len(re.findall(r"\blet\b", header)) != len(lets) or lets != (ROOT_LETS if root_form else []) \
            or premises != ([ROOT_PREMISE] if root_form else []):
        raise ValueError("Lean root lets or launch premise differ from the listed root form")
    fixed = {name for name, _ in lets}
    expected_args = [("payloadType", "SourceDType"),
                     *((name, binder_types[name]) for name in names if name not in fixed)]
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


def lean_errors(text):
    probe = subprocess.run(
        ["lake", "env", "lean", "--stdin"], input=text, text=True,
        capture_output=True, cwd=ROOT, check=False,
    )
    errors = [
        match.group(1) for line in (probe.stdout + probe.stderr).splitlines()
        if (match := re.search(r"\berror(?:\([^)]*\))?: (.*)", line))
    ]
    return probe.returncode, errors


def check_diagnostics(fixture, expected="profiler recording requires ENABLE_PROFILING=False"):
    """Pin the original quotation's first refusal."""
    returncode, errors = lean_errors(fixture)
    # #1476 step 1: the fixture binds the two pinned callees (D2's scan,
    # imported at D3 L40, and the shared transpose) with the checked procedure
    # adapter, so the L170 conditional argument now parses and is selected per
    # rank_in_row route (see check_l170). #1476 Q3 (a) binds the offset-sum
    # actuals at L156 and L158 to fresh aliases, Q2 (i) path-checks the
    # launch-determined loops at L154, L204 and L279, the Q1 (b) readings
    # accept L164, and repeated `pid == 0` tests take the known arm. The first
    # refusal of the complete entry is now the profiler flag: the checked adapter accepts only a statically
    # false ENABLE_PROFILING, and the fixture keeps `profiling` a parameter.
    # Pin the exact message. The repaired quotation fixes it by its root form (ROOT_FORM).
    if returncode != 1 or errors != [expected]:
        raise ValueError(f"unexpected full-source results: {returncode}, {errors}")


# R0 (#1739, coordinator decision tier A): the gate builds the repaired quotation once as this
# module (scripts/local_gate.sh), so the check reads its elaboration instead of re-elaborating it.
FIXED_MODULE = "bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.SourceCasesFixed"


def check_fixed_module(fixture, module):
    """The compiled module is the checked fixture byte for byte."""
    if module != fixture:
        raise ValueError("SourceCasesFixed.lean differs from the checked SourceCasesFixed.lean.in")


def fixed_module_controls(fixture):
    """A one-byte drift between the module and the fixture is refused."""
    drifted = fixture[:-1] + bytes([fixture[-1] ^ 1])
    if not rejected(lambda: check_fixed_module(fixture, drifted), "differs from the checked"):
        raise AssertionError("fixed module control accepted: one-byte drift")
    return 1


def read_fixed_module():
    """Lake built the module from its current text (a build with errors leaves no trace), and its
    kernel is read from the .olean."""
    if subprocess.run(["lake", "build", "--no-build", FIXED_MODULE], cwd=ROOT,
                      capture_output=True, check=False).returncode:
        raise ValueError(f"{FIXED_MODULE} is not built from its current text; run its lake build first")
    returncode, errors = lean_errors(f"import {FIXED_MODULE}\n"
                                     f"#check @VeriTile.Bench.MoeAllToAllInterNode.{KERNEL}\n")
    if returncode != 0 or errors:
        raise ValueError(f"repaired quotation module does not provide the kernel: {returncode}, {errors}")

L170_ARM = "world_size if rank_in_row else num_expert_per_rank"
L171_ARM = "num_expert_per_rank if rank_in_row else world_size"
# The client takes the three pointers the block reads (D3 aliases them at
# L123-L124) as parameters; a bare alias needs the typed-pointer adapter,
# which only a body with distributed pointer calls activates.
L170_CONTEXT = ["world_size = dl.num_ranks()"]


def check_l170(source):
    """Elaborate the pinned L165-L174 block (the scan call whose positional
    argument at L170 is a conditional) in a small client that takes the
    block's three pointers as parameters.
    The arm-swap mutation of L170/L171 must give the other rank_in_row route,
    the true route must pass world_size and num_expert_per_rank, and a runtime
    condition at L170 must be refused."""
    lines = source.splitlines()
    stripped = {line.strip() for line in lines}
    if not all(line in stripped for line in L170_CONTEXT + ["pid = tl.program_id(0)"]):
        raise ValueError("L170 client bindings no longer occur in the pinned source")
    # The fixture binds the scan to D2's prefixBinding because D3 L40 imports it from D2.
    if lines[39] != "from triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset import single_block_prefix_sum_kernel_scan_scan":
        raise ValueError("D3 L40 no longer imports the scan from the D2 file")
    block = lines[164:174]
    if (block[0].strip() != "if not has_input_off:" or block[5].strip() != L170_ARM + ","
            or block[6].strip() != L171_ARM + "," or block[-1].strip() != "__syncthreads()"):
        raise ValueError("pinned L165-L174 block moved")
    block = "\n".join(line[4:] for line in block)

    def client(name, body, binding=""):
        return (f"def {name} (in_splits partial_sum_ptr in_offsets : RegionName) (num_expert_per_rank : Nat)\n"
                "    (rank_in_row : Bool) (num_warps : Nat) : Body :=\n"
                # Route has_input_off = True skips L166-L174; build the route that runs L170.
                "  let has_input_off : Bool := Bool.false\n"
                "  with_checked_dist_procedures [single_block_prefix_sum_kernel_scan_scan :=\n"
                "      VeriTile.Bench.AllToAllVdev2DOffset.prefixBinding] in\n"
                "  with_triton_signature l170Signature in triton {\n" + binding
                + "".join(f"    {line}\n" for line in L170_CONTEXT) + body + "\n}\n\n")

    swapped = block.replace(L170_ARM + ",", "SWAP,").replace(L171_ARM + ",", L170_ARM + ",").replace("SWAP,", L171_ARM + ",")
    runtime = block.replace(L170_ARM, "world_size if pid == 0 else num_expert_per_rank")
    # Direction: on the true route L170/L171 pass world_size, num_expert_per_rank.
    direct = block.replace(L170_ARM + ",", "world_size,").replace(L171_ARM + ",", "num_expert_per_rank,")
    if swapped == block or runtime == block or direct == block:
        raise ValueError("L170 mutations no longer apply")
    text = (
        "import bench.dist.moe.all_to_all_vdev_2d_offset.Kernels\n"
        "import VeriTile.Meta.StatementAudit\n"
        "namespace VeriTile.Bench.MoeAllToAllInterNode.L170Probe\n"
        "open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist\n"
        "open scoped VeriTile.Dist.Frontend.TritonDist\n"
        "open VeriTile.Dist.Frontend.TritonDist.DistProcedures\n"
        # The scan source uses the element-type spelling (D2:51).
        "open VeriTile.Dist.Frontend.TritonExt.PointerElementAlias\n"
        "set_option linter.unusedVariables false\n"
        "set_option maxRecDepth 24000\nset_option maxHeartbeats 60000000\n\n"
        "def l170Signature : CallSignature where\n"
        "  pointers := [(\"in_splits\", .i32), (\"partial_sum_ptr\", .i32), (\"in_offsets\", .i32)]\n"
        "  constexpr := [\"num_expert_per_rank\", \"rank_in_row\", \"has_input_off\", \"num_warps\"]\n\n"
        + client("original", block) + client("swapped", swapped) + client("direct", direct)
        + "theorem swapped_eq (a b c : RegionName) (n w : Nat) (r : Bool) :\n"
        "    swapped a b c n r w = original a b c n (!r) w := by\n"
        "  cases r <;> rfl\n#axiomsClean swapped_eq\n\n"
        "theorem true_route (a b c : RegionName) (n w : Nat) :\n"
        "    original a b c n Bool.true w = direct a b c n Bool.true w := rfl\n"
        "#axiomsClean true_route\n\n"
        "/-- error: distributed source requires stable actuals -/\n#guard_msgs in\n"
        + client("runtime", runtime, "    pid = tl.program_id(0)\n")
        + "end VeriTile.Bench.MoeAllToAllInterNode.L170Probe\n"
    )
    returncode, errors = lean_errors(text)
    if returncode != 0 or errors:
        raise ValueError(f"L170 client: expected elaboration; got {returncode}, {errors}")


# #185 P4: the repaired variant (route M6 (i), decision h (A), and owner
# decision 2026-12-10 (9) items 6 and 7: the relay forwards, LIT-c10 (d)).
# Each entry is (id, pinned lines, [(original text, repaired text), ...]); each
# original text occurs exactly once when its entry is applied. Kernel entries
# apply to the pinned file and to the original quotation, host entries (H*) to
# the pinned file only, because the quotation holds the device body alone.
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
PAD_OFFS = "        offs = tl.arange(0, sig_pad_len)\n"
PAD_ZERO = "        tl.store(signal_pad + offs, 0)\n"
CAS_CLEAR = "        tl.store(signal_pad + offs, 0, mask=(offs >= 1 + nnodes) & (offs < 1 + nnodes + local_world_size))\n"
# C8's window: the quiet and CTA barrier right after the zeroing branch (A13 reading 3).
ZERO_WINDOW = "        libshmem_device.quiet()\n        __syncthreads()\n"
PUSH_PUT_END = '                    tgt_relay,\n                )\n            membar(scope="gl")\n'
FORWARD = (
    "        for fwd_src_node in range(nnodes):\n"
    "            for fwd_idx in range(splits_per_node):\n"
    "                fwd_split = ld(relay_splits + fwd_src_node * splits_per_node + fwd_idx)\n"
    "                fwd_off = ld(relay_offsets + fwd_src_node * splits_per_node + fwd_idx)\n"
    "                libshmem_device.putmem_nbi_block(\n"
    "                    fwd_buffer +\n"
    "                    tl.cast((local_rank * nnodes + fwd_src_node) * max_num_token + fwd_off, tl.int64) * token_len_elem_i64,\n"
    "                    transfer_buffer + tl.cast(fwd_src_node * max_num_token + fwd_off, tl.int64) * token_len_elem_i64,\n"
    "                    tl.cast(fwd_split, tl.int64) * token_len_bytes_i64,\n"
    "                    fwd_idx // num_expert_per_rank + node_id * local_world_size,\n"
    "                )\n"
    "        libshmem_device.quiet()\n"
    "        __syncthreads()\n"
    "        if thread_idx == 0:\n"
    "            for fwd_local_rank in range(local_world_size):\n"
    "                libshmem_device.signal_op(\n"
    "                    fwd_signal + local_rank,\n"
    "                    1,\n"
    "                    libshmem_device.NVSHMEM_SIGNAL_SET,\n"
    "                    fwd_local_rank + node_id * local_world_size,\n"
    "                )\n")
FWD_GET = ("                fwd_buffer + tl.cast((tgt_local_rank * nnodes + src_node) * max_num_token + per_node_off_val,\n"
           "                                     tl.int64) * token_len_elem_i64,\n"
           "                tl.cast(split_val, tl.int64) * token_len_bytes_i64,\n"
           "                rank,\n")
TOKENS_END = "            st(send_recv_num_tokens + stage * 2 + 1, num_recv_tokens, scope='gpu', semantic='release')\n"
PULL_SOURCE = ("                transfer_buffer + tl.cast(src_node * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64,\n"
               "                tl.cast(split_val, tl.int64) * token_len_bytes_i64,\n"
               "                tgt_transfer_rank,\n")
REPAIRS = [
    # C1: issuer quiet before the first grid rendezvous (M6 (i), every rendezvous).
    ("C1", "L178", [(GRID + '    membar(scope="gl")\n', QUIET + GRID + '    membar(scope="gl")\n')]),
    # C2: every pushing thread completes its L215 NBI block puts (and the C10
    # descriptor puts) before the L223 CTA barrier, so thread 0's L226 signal
    # follows their delivery (fence finding, D1).
    ("C2", "L222-224", [(PUSH_TAIL, PUSH_TAIL.replace("            __syncthreads()\n",
                                                      "            libshmem_device.quiet()\n"
                                                      "            __syncthreads()\n"))]),
    # C3: SHMEM-family wait on the local metadata word (A3/W1 conflict at L236).
    ("C3", "L236-237", [(META_WAIT,
     "        libshmem_device.signal_wait_until(exchange_meta_signal, libshmem_device.NVSHMEM_CMP_EQ, 2 * world_size)\n")]),
    # C4: the relay's CTA 0 waits on its own per-node data words; NVSHMEM
    # waits take a local address, so the reader's peer-word poll at L291
    # cannot become one in place. C11 forwards after this wait.
    ("C4", "L272", [(CAS,
     "        for relay_src_node in range(nnodes):\n"
     "            libshmem_device.signal_wait_until(per_node_data_signal + relay_src_node, "
     "libshmem_device.NVSHMEM_CMP_GE, num_pid - 1)\n" + CAS)]),
    # C5: issuer quiet before the second grid rendezvous.
    ("C5", "L273", [(GRID + '    membar(scope="sys")\n', QUIET + GRID + '    membar(scope="sys")\n')]),
    # C6: the reader's plain peer-word poll goes; C12 is the reader's own wait.
    ("C6", "L288-294", [(READER_POLL, "")]),
    # C7: issuer quiet before the closing grid rendezvous.
    ("C7", "L308", [(GRID + "    if pid == 0:\n", QUIET + GRID + "    if pid == 0:\n")]),
    # C8 (owner (9) item 7, Q4 (b)): thread 0 zeroes every signal word with
    # signal_op SET. The plain vector store goes: it cleared only the CAS words,
    # whose one user C15 deletes (owner 2026-12-11, #1451 Q-a (b)). Its index
    # vector `offs` (L141) goes with it, as it had no other use (owner
    # 2026-12-13, A13 reading 3). The zeroing is followed immediately by a quiet,
    # which completes the SETs, and a CTA barrier, before the L140 store and the
    # L142 PE barrier (owner 2026-12-13 list 18 item 1a: entry (b) of reading 3
    # takes entry (a)'s one-quiet window).
    ("C8", "L139-142", [
        (PAD_OFFS + PAD_ZERO,
         "        if thread_idx == 0:\n"
         "            for zero_word in range(1 + nnodes):\n"
         "                libshmem_device.signal_op(signal_pad + zero_word, 0, libshmem_device.NVSHMEM_SIGNAL_SET, rank)\n"
         "            for zero_word in range(local_world_size):\n"
         "                libshmem_device.signal_op(fwd_signal + zero_word, 0, libshmem_device.NVSHMEM_SIGNAL_SET, rank)\n"
         + ZERO_WINDOW)]),
    # C9: names for the relay's descriptor words (the per_node_offsets
    # parameter's region, unused by the pin, grown to 2 * nsplits by H1), the
    # reader's forward words (spare signal-pad words) and the forward slots
    # (after the send segment, H2).
    ("C9", "L128, L133", [
        ("    per_node_offsets = trans_in_splits_offsets + nsplits\n",
         "    relay_splits = per_node_offsets\n"
         "    relay_offsets = relay_splits + nsplits\n"
         "    per_node_offsets = trans_in_splits_offsets + nsplits\n"),
        ("    intra_barrier_signal = signal_pad + 1 + nnodes\n",
         "    intra_barrier_signal = signal_pad + 1 + nnodes\n"
         "    fwd_signal = signal_pad + 1 + nnodes + local_world_size\n"
         "    fwd_buffer = transfer_buffer + tl.cast((nnodes + 1) * max_num_token, tl.int64) * token_len_elem_i64\n")]),
    # C10: each pushed split also sends its size and relay offset to the relay,
    # before C2's quiet, so the relay can forward it.
    ("C10", "L215-220", [(PUSH_PUT_END,
     "                    tgt_relay,\n                )\n"
     "                libshmem_device.putmem_nbi_block(relay_splits + node_id * splits_per_node + idx, "
     "in_splits + split_id, splits_elem_size, tgt_relay)\n"
     "                libshmem_device.putmem_nbi_block(relay_offsets + node_id * splits_per_node + idx,\n"
     "                                                 per_node_offsets + tgt_rank * num_expert_per_rank + eid,\n"
     "                                                 splits_elem_size, tgt_relay)\n"
     '            membar(scope="gl")\n')]),
    # C11: after C4, the relay forwards every received split to its reader on
    # this node (put, quiet, CTA barrier, then a SET signal on the reader's own
    # word for this relay): LIT-c06, as T03 K4's relay.
    ("C11", "L272", [(CAS, FORWARD + CAS)]),
    # C12: every reading thread waits on its own forward words, one per relay.
    ("C12", "L278", [("    num_push_pids = num_pid - 1\n",
     "    for fwd_relay in range(local_world_size):\n"
     "        libshmem_device.signal_wait_until(fwd_signal + fwd_relay, libshmem_device.NVSHMEM_CMP_EQ, 1)\n"
     "    num_push_pids = num_pid - 1\n")]),
    # C13: the reader gets from its own forward slot, not from the relay.
    ("C13", "L301-303", [(PULL_SOURCE, FWD_GET)]),
    # C14: every reading thread also waits on its own metadata word before it
    # loads recv_offsets, which the exchange's put-with-signal delivered; CTA
    # 0's C3 wait alone would reach the other CTAs only through GR2 (a CUDA step).
    ("C14", "L278", [("    num_push_pids = num_pid - 1\n",
     "    libshmem_device.signal_wait_until(exchange_meta_signal, libshmem_device.NVSHMEM_CMP_EQ, 2 * world_size)\n"
     "    num_push_pids = num_pid - 1\n")]),
    # C15 (owner 2026-12-11, #1451 Q-a (b)): delete the L272 intra-node CAS
    # barrier. Not a defect fix: after C11 it orders no data. Applied after C4
    # and C11, which insert before it. The L273 `.sys` membar stays.
    ("C15", "L272", [(CAS, "")]),
    # C16 (owner list 24, 2026-12-14: probe as a deviation; accepted in owner list 29;
    # #1534 row 5, option (b')): a CTA barrier right
    # after thread 0's token-count branch, where the pinned CAS block barrier that C15
    # deletes ended with one. Not a defect fix: the CTA work after it does not touch
    # send_recv_num_tokens. The front end requires it as the closing barrier of the
    # thread-0 implicit region (A14), read as that region's closer on a lane-source path.
    ("C16", "L271", [(TOKENS_END, TOKENS_END + "        __syncthreads()\n")]),
    # H1: the descriptor region (C9/C10) needs 2 * nsplits words.
    ("H1", "L360, L369, L437", [
        ("        assert self.split_meta_buf.numel() >= 9 * self.nsplits\n",
         "        assert self.split_meta_buf.numel() >= 10 * self.nsplits\n"),
        ("        self.per_node_offsets = self.split_meta_buf[8 * self.nsplits:9 * self.nsplits]\n",
         "        self.per_node_offsets = self.split_meta_buf[8 * self.nsplits:10 * self.nsplits]\n"),
        ("    split_meta_buf = nvshmem_create_tensor((9 * nsplits, ), dtype=SPLIT_DTYPE)\n",
         "    split_meta_buf = nvshmem_create_tensor((10 * nsplits, ), dtype=SPLIT_DTYPE)\n")]),
    # H2: world_size forward slots after the send segment, which is bounded so
    # that a long input cannot reach them.
    ("H2", "L380-382, L452", [
        ("        assert self.data_meta_buf.numel() >= (self.nnodes +\n"
         "                                              1) * self.max_recv_elem_per_rank, \"data_meta_buf must be large enough\"\n"
         "        self.send_data = self.data_meta_buf[self.nnodes * self.max_recv_elem_per_rank:]\n",
         "        assert self.data_meta_buf.numel() >= (self.nnodes + 1 + self.world_size) * self.max_recv_elem_per_rank, \\\n"
         "            \"data_meta_buf must be large enough\"\n"
         "        self.send_data = self.data_meta_buf[self.nnodes * self.max_recv_elem_per_rank:(self.nnodes + 1) *\n"
         "                                            self.max_recv_elem_per_rank]\n"),
        ("    data_elem = (nnodes + 1) * max_recv_elem_per_rank  # send(1) + recv(1) + transfer(nnodes)\n",
         "    data_elem = (nnodes + 1 + world_size) * max_recv_elem_per_rank  # transfer(nnodes) + send(1) + forward(world_size)\n")]),
]
HOST = {"H1", "H2"}
# Non-repair changes: front-end spellings that fix no defect and leave the
# program unchanged. Listed apart from C1-C16/H1-H2, applied after them.
CAST = "(tl.cast(nsplits, tl.int32) - 1)"
NON_REPAIRS = [
    # N1 (#1534 refusal 3, coordinator decision 3c): the front end lowers
    # program-index arithmetic in Nat and refuses `p + nsplits - 1`
    # (pin L267-271; fixed source L281-286 before N2).
    # `nsplits` is already int32 in Triton, so the explicit cast changes no
    # value; it selects the existing signed-cast lowering. That lowering
    # wraps only the operand to int32: the `- 1` is unbounded Int and the
    # offset is clamped to Nat, so it matches Triton only for
    # 1 <= nsplits < 2^31. At `nsplits = 0` the model reads `p + 0` where
    # Triton reads `p - 1`. The D3 theorem must assume or derive
    # `nsplits >= 1`; `nsplits = world_size * num_expert_per_rank` (pin L119,
    # host L438), 4 at #1534's 2 x 2 geometry (the model's `inSplitsCell`).
    ("N1", "L267-271", [
        ("ld(in_offsets + nsplits - 1, ", f"ld(in_offsets + {CAST}, "),
        ("in_splits + nsplits - 1, ", f"in_splits + {CAST}, "),
        ("ld(out_source_offset + nsplits - 1, ", f"ld(out_source_offset + {CAST}, "),
        ("out_splits + nsplits - 1, ", f"out_splits + {CAST}, ")]),
    # N2 (#1534 refusal 2, coordinator decision 2b): the store conversion of
    # VeriTile/Triton/ refuses rebinding a pointer alias under runtime control
    # (pin L155; fixed source L164 before N2), and that directory changes only
    # by upstream port. `rank_in_row` is constexpr and the alias is read only
    # after the transpose, so choosing the table once at pin L137 (fixed
    # source L141) reads the same pointer on every launch.
    ("N2", "L137, L155", [
        ("    rank_major_in_splits = in_splits\n",
         "    rank_major_in_splits = in_splits if rank_in_row else trans_in_splits\n"),
        ("            )\n            rank_major_in_splits = trans_in_splits\n", "            )\n")]),
]
FIXED_CHANGES = ("patched against the pinned source; #185 repair route M6 (i) and the relay-forwarding protocol "
                 "(owner decision 2026-12-10 (9) items 6-7): issuer quiet before the grid rendezvous and the signals, "
                 "SHMEM-family waits, signal words zeroed with signal_op SET, the relay forwards each split to its "
                 "reader with put, quiet and signal, the reader waits on its own words and reads its own memory, "
                 "host buffers grown for the descriptors and forward slots, the L272 CAS barrier and its flag clear deleted "
                 "(owner 2026-12-11, #1451 Q-a (b)), a CTA barrier closing thread 0's token-count branch in its place "
                 "(#1534 row 5; a deviation, probed under owner list 24 and accepted by the owner in list 29, 2026-12-14) (C1-C16, H1-H2 in check_sources.py); "
                 "non-repair changes N1-N2 for the front end (#1534): an explicit int32 cast of nsplits at L267-271, "
                 "rank_major_in_splits chosen once at L137 (L155 dropped)")
FIXED_FIXTURE_CHANGES = ("transcribed to Lean; complete repaired device body (C1-C16 and non-repairs N1-N2 in check_sources.py); "
                         "the two pinned callees bound as checked procedures; reading 4 enabled (READING4_OPTION); "
                         "root form (ROOT_FORM): cooperative launch and disabled profiling as root lets, "
                         "launch premise nnodes > 0, maxHeartbeats 240000000")
# Reading 4 (warp-strided puts, D3 decision page §5 item 2; clause 134fba6c…, signed 2026-12-15): the
# repaired quotation is one of the two places scripts/check_implicit_region_exceptions.py
# allows the option. It is a Lean-only change of the quotation, not of the source.
READING4_OPTION = "set_option tritonDist.warpStridedPuts true in\n"
READING4_DEF = f"def {KERNEL}\n"
# The positive control of reading 4 is this source block (fixed L195-L214), verbatim.
READING4_TEST = ROOT / "tests/lean/dist/WarpStridedPuts.lean"
READING4_LOOP = (195, 214)


def enable_reading4(fixture_body):
    if fixture_body.count(READING4_DEF) != 1:
        raise ValueError("reading 4: kernel definition not found once in the quotation")
    return fixture_body.replace(READING4_DEF, READING4_OPTION + READING4_DEF, 1)


def check_warp_count(source):
    """Reading 4 cover condition (i): the kernel declares a constexpr named exactly
    `num_warps`, the launch passes `num_warps=32` once, and nothing selects warp
    specialization (which overrides the warp count). That the CTA then has
    `num_warps` warps is Triton's launcher, an assumption (A14 lists the
    launched block size as not checked)."""
    tree = ast.parse(source)
    kernel = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == KERNEL)
    constexpr = [arg.arg for arg in kernel.args.args
                 if arg.annotation is not None and ast.unparse(arg.annotation) == "tl.constexpr"]
    if constexpr.count("num_warps") != 1:
        raise ValueError("reading 4: the kernel must declare the constexpr parameter num_warps once")
    launches = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Subscript) and ast.unparse(node.func.value) == KERNEL]
    passed = [ast.unparse(kw.value) for call in launches for kw in call.keywords if kw.arg == "num_warps"]
    if len(launches) != 1 or passed != ["32"]:
        raise ValueError("reading 4: the launch must pass num_warps=32 once")
    special = {"warp_specialize", "num_consumer_groups", "num_buffers_warp_spec"}
    if any(isinstance(node, ast.keyword) and node.arg in special for node in ast.walk(tree)):
        raise ValueError("reading 4: warp specialization would override the warp count")


def check_reading4_control(fixed):
    """The positive control in the test file is the fixed source's exchange loop."""
    first, last = READING4_LOOP
    block = "\n".join(fixed.split("\n")[first - 1:last]) + "\n"
    if not block.startswith("    if pid == 0:\n        for tgt_rank in range(warp_id, world_size, num_warps):"):
        raise ValueError("reading 4: fixed L195-L214 is no longer the warp-strided exchange loop")
    test = READING4_TEST.read_text()
    start = test.find("def d3Exchange ")
    if start < 0 or block not in test[start:test.find("\ndef ", start + 1)]:
        raise ValueError("reading 4: the positive control no longer quotes fixed L195-L214 verbatim")


def reading4_controls(fixed):
    """Each mutation of the launch or the kernel is refused by check_warp_count."""
    body = split_header(fixed)[1]
    cases = [
        (body.replace("        num_warps=32,\n", "        num_warps=16,\n", 1), "num_warps=32 once"),
        (body.replace("        num_warps=32,\n", "", 1), "num_warps=32 once"),
        (body.replace("    num_warps: tl.constexpr = 32,\n", "    n_warps: tl.constexpr = 32,\n", 1),
         "constexpr parameter num_warps"),
        (body.replace("        num_warps=32,\n", "        num_warps=32,\n        warp_specialize=True,\n", 1),
         "warp specialization"),
    ]
    for text, reason in cases:
        if text == body or not rejected(lambda: check_warp_count(text), reason):
            raise AssertionError(f"reading 4 launch control accepted: {reason}")
    return len(cases)


def apply_repairs(text, skip=None, host=True):
    for name, _, pairs in REPAIRS + NON_REPAIRS:
        if name == skip or (name in HOST and not host):
            continue
        for old, new in pairs:
            if text.count(old) != 1:
                raise ValueError(f"{name}: original text not found exactly once")
            text = text.replace(old, new, 1)
    return text


# A13 reading 3 (#1476, C8 and C11; signed 2026-12-15, owner list 34): the repaired quotation is one of the
# places scripts/check_implicit_region_exceptions.py allows the option. It is a Lean-only change
# of the quotation, not of the source.
READING3_OPTION = ("-- A13 reading 3 (#1476, C8 and C11; signed 2026-12-15, owner list 34); Coverage allowlist in\n"
                   "-- scripts/check_implicit_region_exceptions.py.\n"
                   "set_option tritonDist.a13Reading3 true in\n")
READING3_DEF = f"def {KERNEL}\n"


def enable_reading3(fixture_body):
    if fixture_body.count(READING3_DEF) != 1:
        raise ValueError("reading 3: kernel definition not found once in the quotation")
    return fixture_body.replace(READING3_DEF, READING3_OPTION + READING3_DEF, 1)


# A13 reading (b′) (D3 row 5, C16; owner list 24, 2026-12-14: probe as a deviation; signed
# with C16 accepted in owner list 29): the repaired quotation is one of the places
# scripts/check_implicit_region_exceptions.py allows the option. A Lean-only change of the quotation.
READINGB5_OPTION = ("-- A13 reading (b′) (D3 row 5, C16; signed 2026-12-14, owner list 29); Coverage allowlist in\n"
                    "-- scripts/check_implicit_region_exceptions.py.\n"
                    "set_option tritonDist.a13ReadingB5 true in\n")
# The positive control of reading (b′) is this source block (fixed L268-L290), verbatim.
READINGB5_TEST = ROOT / "tests/lean/dist/CheckedLaneScope.lean"
READINGB5_BLOCK = (268, 290)


def enable_reading_b5(fixture_body):
    if fixture_body.count(READING3_DEF) != 1:
        raise ValueError("reading (b′): kernel definition not found once in the quotation")
    return fixture_body.replace(READING3_DEF, READINGB5_OPTION + READING3_DEF, 1)


def check_reading_b5_control(fixed):
    """The positive control in the test file is the fixed source's token-count branch with its
    C16 barrier, between the D2 scan's closing barrier and the relay wait."""
    first, last = READINGB5_BLOCK
    lines = fixed.split("\n")[first - 1:last]
    block = "\n".join(lines) + "\n"
    if (lines[0] != "        __syncthreads()" or lines[1] != "        single_block_prefix_sum_kernel_scan_scan("
            or lines[11] != "        if thread_idx == 0:" or lines[20] != "        __syncthreads()"):
        raise ValueError("reading (b′): fixed L268-L290 is no longer the scan, the token-count branch and C16")
    test = READINGB5_TEST.read_text()
    start = test.find("def d3TokenCloser ")
    if start < 0 or block not in test[start:test.find("\ndef ", start + 1)]:
        raise ValueError("reading (b′): the positive control no longer quotes fixed L268-L290 verbatim")


def root_form_controls(fixed, fixed_fixture):
    """check_launch accepts only the listed root lets and premise: each mutation is refused."""
    body = split_header(fixed)[1]
    lets = "".join(f"  let {name} : Bool := {value}\n" for name, value in ROOT_LETS)
    cases = [
        # An unlisted parameter turned into a root let, and one dropped outright.
        (fixed_fixture.replace("    (has_input_off : Bool) (num_warps", "    (num_warps", 1)
         .replace(lets, lets + "  let has_input_off : Bool := Bool.false\n", 1), "root lets"),
        (fixed_fixture.replace("    (has_input_off : Bool) (num_warps", "    (num_warps", 1), "parameter order"),
        (fixed_fixture.replace("let profiling : Bool := Bool.false", "let profiling : Bool := Bool.true", 1),
         "root lets"),
        (fixed_fixture.replace("  let launch_cooperative_grid : Bool := Bool.true\n", "", 1), "root lets"),
        (fixed_fixture.replace("    (has_input_off : Bool) (num_warps",
                               "    (launch_cooperative_grid has_input_off : Bool) (num_warps", 1),
         "parameter order"),
        (fixed_fixture.replace(f" {ROOT_PREMISE} in", " in", 1), "launch premise"),
        (fixed_fixture.replace(ROOT_PREMISE, "launch_positive [world_size]", 1), "launch premise"),
    ]
    for text, reason in cases:
        if text == fixed_fixture or not rejected(lambda: check_launch(body, text, root_form=True), reason):
            raise AssertionError(f"root form control accepted: {reason}")
    if not rejected(lambda: check_launch(body, fixed_fixture), "root form"):
        raise AssertionError("root form accepted without the root-form flag")
    return len(cases) + 1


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


def is_wait_loop(stmt, rng, word, cmp_, value):
    return (isinstance(stmt, ast.For) and ast.unparse(stmt.iter) == rng and len(stmt.body) == 1
            and is_call(stmt.body[0], "libshmem_device.signal_wait_until",
                        f"{word} + {ast.unparse(stmt.target)}", cmp_, value))


def signal_tail(kernel, word):
    """The statement list holding the `if thread_idx == 0` signal on `word`, and the signal's index."""
    ifs = [n for n in ast.walk(kernel) if isinstance(n, ast.If) and ast.unparse(n.test) == "thread_idx == 0"
           and any(ast.unparse(c.args[0]) == word for c in walk_calls(n, "libshmem_device.signal_op"))]
    if len(ifs) != 1:
        raise ValueError(f"expected one signal on {word}")
    tail = next(node.body for node in ast.walk(kernel) if isinstance(getattr(node, "body", None), list)
                and ifs[0] in node.body)
    return tail, tail.index(ifs[0])


def puts_completed_before(tail, k, reason):
    """Every NBI block put before the signal precedes the last quiet, and a CTA barrier follows that quiet."""
    quiets = [i for i, stmt in enumerate(tail[:k]) if is_call(stmt, "libshmem_device.quiet")]
    q = quiets[-1] if quiets else -1
    puts = [i for i, stmt in enumerate(tail[:k]) if walk_calls(stmt, "libshmem_device.putmem_nbi_block")]
    if q < 0 or not puts or puts[-1] > q or not any(is_call(stmt, "__syncthreads") for stmt in tail[q + 1:k]):
        raise ValueError(reason)


def verify_repair_semantics(source):
    """Properties of the repaired kernel, independent of the REPAIRS table."""
    body = kernel_body(source)
    kernel = ast.Module(body=body, type_ignores=[])
    assigns = {ast.unparse(s.targets[0]): (i, ast.unparse(s.value)) for i, s in enumerate(body)
               if isinstance(s, ast.Assign) and len(s.targets) == 1 and ast.unparse(s.targets[0]) in
               {"relay_splits", "relay_offsets", "fwd_signal", "fwd_buffer"}}
    rebind = next((i for i, s in enumerate(body) if isinstance(s, ast.Assign)
                   and ast.unparse(s) == "per_node_offsets = trans_in_splits_offsets + nsplits"), -1)
    if (assigns.get("relay_splits", (rebind, ""))[0] >= rebind
            or {k: v for k, (_, v) in assigns.items()} != {
                "relay_splits": "per_node_offsets", "relay_offsets": "relay_splits + nsplits",
                "fwd_signal": "signal_pad + 1 + nnodes + local_world_size",
                "fwd_buffer": "transfer_buffer + tl.cast((nnodes + 1) * max_num_token, tl.int64) * token_len_elem_i64"}):
        raise ValueError("descriptor, forward-word or forward-slot names differ")  # C9
    if walk_calls(kernel, "barrier_all_intra_node_atomic_cas_block"):
        raise ValueError("the L272 intra-node CAS barrier must be deleted")  # C15
    grids = [i for i, stmt in enumerate(body) if is_call(stmt, "barrier_on_this_grid")]
    if len(grids) != 3 or any(not is_call(body[i - 1], "libshmem_device.quiet") for i in grids):
        raise ValueError("each grid rendezvous must follow the issuer's quiet")  # C1, C5, C7
    # The original's only while loops are the two polls that C3 and C6 remove.
    if (walk_calls(kernel, "ld_acquire") or walk_calls(kernel, "dl.symm_at")
            or any(isinstance(n, ast.While) for n in ast.walk(kernel))):
        raise ValueError("a plain or peer-word poll remains")  # C3, C6
    # C8: no plain store reaches a signal word; thread 0 zeroes them with SET; the
    # branch is followed immediately by a quiet and a CTA barrier, before the PE barrier.
    setup = next(s for s in body if isinstance(s, ast.If) and ast.unparse(s.test) == "pid == 0"
                 and any(is_call(t, "libshmem_device.barrier_all_block") for t in s.body))
    # Every name bound to a signal-pad address (signal_pad and its aliases at L133);
    # no plain store anywhere in the kernel may target one of them.
    pad = {"signal_pad"} | {ast.unparse(s.targets[0]) for s in body if isinstance(s, ast.Assign)
                            and len(s.targets) == 1 and ast.unparse(s.value).split(" + ")[0] == "signal_pad"}
    stores = [ast.unparse(c) for name in ("tl.store", "st") for c in walk_calls(kernel, name)
              if c.args and ast.unparse(c.args[0]).split(" + ")[0] in pad]
    zero = [s for s in setup.body if isinstance(s, ast.If) and ast.unparse(s.test) == "thread_idx == 0"
            and walk_calls(s, "libshmem_device.signal_op")]
    pe = next(i for i, t in enumerate(setup.body) if is_call(t, "libshmem_device.barrier_all_block"))
    want = ["for zero_word in range(1 + nnodes):\n    libshmem_device.signal_op(signal_pad + zero_word, 0, "
            "libshmem_device.NVSHMEM_SIGNAL_SET, rank)",
            "for zero_word in range(local_world_size):\n    libshmem_device.signal_op(fwd_signal + zero_word, 0, "
            "libshmem_device.NVSHMEM_SIGNAL_SET, rank)"]
    if (stores
            or len(zero) != 1 or [ast.unparse(s) for s in zero[0].body] != want
            or not (setup.body.index(zero[0]) + 2 < pe
                    and is_call(setup.body[setup.body.index(zero[0]) + 1], "libshmem_device.quiet")
                    and is_call(setup.body[setup.body.index(zero[0]) + 2], "__syncthreads"))):
        raise ValueError("signal words must be zeroed by signal_op SET, followed immediately by a quiet and a CTA "
                         "barrier before the PE barrier")
    # C2 + C10: the pushed data and both descriptors precede the push quiet, then a CTA barrier, then the signal.
    tail, k = signal_tail(kernel, "per_node_data_signal + node_id")
    puts_completed_before(tail, k, "the relay signal must follow every pushing thread's quiet and a CTA barrier")
    dests = {ast.unparse(c.args[0]) for c in walk_calls(ast.Module(body=tail[:k], type_ignores=[]),
                                                         "libshmem_device.putmem_nbi_block")
             if ast.unparse(c.args[3]) == "tgt_relay"}
    if not {"relay_splits + node_id * splits_per_node + idx", "relay_offsets + node_id * splits_per_node + idx"} <= dests:
        raise ValueError("each pushed split must carry its size and relay offset to the relay")  # C10
    # CTA 0's metadata block: the one that stores the host counters (L270-271, unrepaired).
    cta0 = [s for s in body if isinstance(s, ast.If) and ast.unparse(s.test) == "pid == 0"
            and any(ast.unparse(c.args[0]).startswith("send_recv_num_tokens") for c in walk_calls(s, "st"))]
    if len(cta0) != 1 or not is_call(cta0[0].body[0], "libshmem_device.signal_wait_until", "exchange_meta_signal",
                                     "libshmem_device.NVSHMEM_CMP_EQ", "2 * world_size"):
        raise ValueError("CTA 0 must first wait on the metadata word with a SHMEM-family wait")  # C3
    block = cta0[0].body
    tokens = [i for i, t in enumerate(block) if isinstance(t, ast.If) and ast.unparse(t.test) == "thread_idx == 0"
              and any(ast.unparse(c.args[0]).startswith("send_recv_num_tokens") for c in walk_calls(t, "st"))]
    if len(tokens) != 1 or tokens[0] + 1 >= len(block) or not is_call(block[tokens[0] + 1], "__syncthreads"):
        raise ValueError("thread 0's token-count branch must be followed immediately by a CTA barrier")  # C16
    # C16 is not a defect fix: no CTA work after the branch names send_recv_num_tokens or an alias of it.
    roots, size = {"send_recv_num_tokens"}, 0
    while size != len(roots):
        size = len(roots)
        roots |= {n.id for a in ast.walk(kernel) if isinstance(a, ast.Assign)
                  and any(isinstance(v, ast.Name) and v.id in roots for v in ast.walk(a.value))
                  for t in a.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    later = block[tokens[0] + 1:] + body[body.index(cta0[0]) + 1:]
    if any(isinstance(n, ast.Name) and n.id in roots for s in later for n in ast.walk(s)):
        raise ValueError("no CTA work after thread 0's token-count branch may name send_recv_num_tokens")  # C16
    waits = [i for i, t in enumerate(block) if is_wait_loop(t, "range(nnodes)", "per_node_data_signal",
                                                            "libshmem_device.NVSHMEM_CMP_GE", "num_pid - 1")]
    if len(waits) != 1:
        raise ValueError("the relay must wait on every per-node data word before it forwards")  # C4
    # C11: right after the relay wait: the forward loop (reads of the relay's own
    # memory and puts to this node's readers), quiet, CTA barrier, SET signal.
    w = waits[0]
    fwd = block[w + 1] if w + 1 < len(block) else None
    ftail, fk = signal_tail(kernel, "fwd_signal + local_rank")
    sig = ftail[fk]
    if (ftail is not block or fk != w + 4 or not isinstance(fwd, ast.For)
            or not [ast.unparse(c.args[1]).split(" + ")[0] for c in walk_calls(fwd, "libshmem_device.putmem_nbi_block")]
            == ["transfer_buffer"] or ast.unparse(walk_calls(fwd, "libshmem_device.putmem_nbi_block")[0].args[3])
            != "fwd_idx // num_expert_per_rank + node_id * local_world_size"
            or [[ast.unparse(a) for a in c.args[1:]] for c in walk_calls(sig, "libshmem_device.signal_op")]
            != [["1", "libshmem_device.NVSHMEM_SIGNAL_SET", "fwd_local_rank + node_id * local_world_size"]]):
        raise ValueError("the relay must forward after its own wait, then quiet, a CTA barrier and a SET signal")
    puts_completed_before(ftail, fk, "the relay must forward after its own wait, then quiet, a CTA barrier and a SET signal")
    # C12 + C13: after the second grid rendezvous every reading thread waits on
    # its own forward words, and every get reads the reader's own forward slot.
    pull = next(i for i, s in enumerate(body) if isinstance(s, ast.For) and walk_calls(s, "libshmem_device.getmem_block"))
    if not any(is_wait_loop(s, "range(local_world_size)", "fwd_signal", "libshmem_device.NVSHMEM_CMP_EQ", "1")
               for s in body[grids[1] + 1:pull]):
        raise ValueError("the reader must wait on its own forward words before reading")  # C12
    if not any(is_call(s, "libshmem_device.signal_wait_until", "exchange_meta_signal",
                       "libshmem_device.NVSHMEM_CMP_EQ", "2 * world_size") for s in body[grids[1] + 1:pull]):
        raise ValueError("every reading thread must wait on its own metadata word before reading recv_offsets")  # C14
    gets = walk_calls(kernel, "libshmem_device.getmem_block")
    if not gets or any(ast.unparse(g.args[3]) != "rank" or not ast.unparse(g.args[1]).startswith("fwd_buffer + ")
                       for g in gets):
        raise ValueError("the reader must read only its own forward slots")  # C13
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
    # C11's window (A13 reading 3, owner list 18 item 1e): the signal branch is the last
    # statement of CTA 0's `if pid == 0` block, and the next kernel statement, outside
    # that block, is the issuer's quiet, followed immediately by the grid barrier.
    # Checked last: the second P8 control reads metadata at that spot.
    after_cta0 = body.index(cta0[0]) + 1
    if (fk != len(block) - 1 or not is_call(body[after_cta0], "libshmem_device.quiet")
            or not is_call(body[after_cta0 + 1], "barrier_on_this_grid")):
        raise ValueError("the forward signal must end CTA 0's block, followed immediately by the issuer's quiet "
                         "and the grid barrier")


def verify_host(source):
    """H1, H2: the host allocates the descriptor words and the forward slots the kernel uses."""
    functions = {node.name: node for node in ast.walk(ast.parse(source))
                 if isinstance(node, ast.FunctionDef)}
    stmts = {ast.unparse(s) for name in ("create_context", "__post_init__") for s in ast.walk(functions[name])
             if isinstance(s, (ast.Assign, ast.Assert))}
    if not {"split_meta_buf = nvshmem_create_tensor((10 * nsplits,), dtype=SPLIT_DTYPE)",
            "assert self.split_meta_buf.numel() >= 10 * self.nsplits",
            "self.per_node_offsets = self.split_meta_buf[8 * self.nsplits:10 * self.nsplits]"} <= stmts:
        raise ValueError("host descriptor region differs")  # H1
    if not {"data_elem = (nnodes + 1 + world_size) * max_recv_elem_per_rank",
            "assert self.data_meta_buf.numel() >= (self.nnodes + 1 + self.world_size) * self.max_recv_elem_per_rank, "
            "'data_meta_buf must be large enough'",
            "self.send_data = self.data_meta_buf[self.nnodes * self.max_recv_elem_per_rank:(self.nnodes + 1) * "
            "self.max_recv_elem_per_rank]"} <= stmts:
        raise ValueError("host forward slots differ")  # H2


# D3 Result launch premise (owner lists 23 item 16 and 24 item 4): the five metadata
# parameters are the slices [2k*n, (2k+2)*n), n = nsplits, of one split_meta_buf of
# 10 * n words (fixed L403-L407, L476; launch L574-L578), and transfer_buffer is all of
# data_meta_buf, of which input is one slice (L420-L422; launch L586-L587). The front end
# takes distinct pointer parameters to be disjoint (reading 4, and reading 5 if adopted); every
# access staying in its own slice is the premise itself and is not checked here.
SEGMENTS = ["in_splits_offsets", "trans_in_splits_offsets", "recv_splits_offsets",
            "out_splits_offsets", "per_node_offsets"]
SEGMENT_STMTS = [f"self.{name} = self.split_meta_buf[{f'{2 * k} * self.nsplits' if k else '0'}:"
                 f"{2 * k + 2} * self.nsplits]" for k, name in enumerate(SEGMENTS)]
DATA_STMTS = ["self.send_data = self.data_meta_buf[self.nnodes * self.max_recv_elem_per_rank:(self.nnodes + 1) * "
              "self.max_recv_elem_per_rank]", "self.transfer_buffer = self.data_meta_buf"]


def check_segments(source):
    """Each metadata slice, send_data and transfer_buffer is assigned exactly once, as pinned."""
    assigned = [ast.unparse(node) for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Attribute) and t.attr in {*SEGMENTS, "send_data", "transfer_buffer"}
                        for t in node.targets)]
    if sorted(assigned) != sorted(SEGMENT_STMTS + DATA_STMTS):
        raise ValueError("host segment slicing differs from the launch premise")


def segment_controls(fixed):
    """An overlapping slice or a second binding of a segment is refused."""
    body = split_header(fixed)[1]
    cases = [
        body.replace("self.split_meta_buf[2 * self.nsplits:4 * self.nsplits]",
                     "self.split_meta_buf[0:2 * self.nsplits]", 1),
        body.replace("        self.local_store_offset =",
                     "        self.recv_splits_offsets = self.in_splits_offsets\n        self.local_store_offset =", 1),
        body.replace("self.transfer_buffer = self.data_meta_buf\n", "self.transfer_buffer = self.send_data\n", 1),
    ]
    for text in cases:
        if text == body or not rejected(lambda: check_segments(text), "segment slicing"):
            raise AssertionError("host segment control accepted")
    return len(cases)


# P10 enumeration (#1792; owner list 39 item 10(g)): every pointer argument of every call in the
# repaired kernel, with the pointer parameter it is derived from (bindings in program order, so the
# fixed L133 rebinding of `per_node_offsets` to `trans_in_splits_offsets + nsplits` counts; pointer
# names are bound only at the kernel's top level, never inside a branch, loop or region). P10 itself
# (reading 4's cover condition (iii)) stays a launch premise: the check pins which accesses go through
# a source parameter of the exchange loop and that their offsets read no memory; that they stay in
# range is the Lean range proof after D3 is signed. The accesses whose offset or size is read from
# split metadata are the ones the launch premise P11 (d3_splits_within_buffers) bounds.
P10_SOURCE_PARAMS = {"in_splits_offsets", "trans_in_splits_offsets"}
IN, TRANS = ("in_splits_offsets",), ("trans_in_splits_offsets",)
BOTH = IN + TRANS
# (callee, argument, text, pointer parameters the argument is derived from)
P10_ACCESSES = sorted([
    ("transpose_kernel", "0", "in_splits", IN),  # fixed L157
    ("transpose_kernel", "1", "trans_in_splits", TRANS),  # fixed L158
    ("single_block_prefix_sum_kernel_scan_scan", "0", "rank_major_in_splits + nid * splits_per_node", BOTH),  # L167
    ("single_block_prefix_sum_kernel_scan_scan", "2", "per_node_offsets + nid * splits_per_node", TRANS),  # L169
    ("single_block_prefix_sum_kernel_scan_scan", "0", "in_splits", IN),  # fixed L178
    ("single_block_prefix_sum_kernel_scan_scan", "2", "in_offsets", IN),  # fixed L180
    ("libshmem_device.putmem_signal_nbi_warp", "1", "rank_major_in_splits + tgt_rank * num_expert_per_rank", BOTH),  # L199
    ("libshmem_device.putmem_signal_nbi_warp", "1", "per_node_offsets + tgt_rank * num_expert_per_rank", TRANS),  # L208
    ("ld", "0", "in_splits + split_id", IN),  # fixed L224
    ("ld", "0", "in_offsets + split_id", IN),  # fixed L225
    ("ld", "0", "per_node_offsets + tgt_rank * num_expert_per_rank + eid", TRANS),  # fixed L226
    ("libshmem_device.putmem_nbi_block", "1", "in_splits + split_id", IN),  # fixed L234
    ("libshmem_device.putmem_nbi_block", "1", "per_node_offsets + tgt_rank * num_expert_per_rank + eid", TRANS),  # L236
    ("ld", "0", "in_offsets + (tl.cast(nsplits, tl.int32) - 1)", IN),  # fixed L280
    ("ld", "0", "in_splits + (tl.cast(nsplits, tl.int32) - 1)", IN),  # fixed L281
])
# The three calls whose pointer offset or size is read from split metadata (fixed L227-L233,
# L295-L301, L335-L341), by callee and pointer parameters; P11 bounds them.
P11_ACCESSES = sorted([
    ("libshmem_device.putmem_nbi_block", ("input", "transfer_buffer")),
    ("libshmem_device.putmem_nbi_block", ("transfer_buffer",)),
    ("libshmem_device.getmem_block", ("output", "transfer_buffer")),
])
P10_EXCHANGE_LOOP = "range(warp_id, world_size, num_warps)"
# Every other call counts as a memory read (ld, ld_acquire, tl.load, a helper, ...).
PURE_CALLS = {"tl.cast", "tid", "tl.program_id", "tl.num_programs", "dl.rank", "dl.num_ranks", "tl.constexpr",
              "tl.arange", "range"}


def p10_enumerate(fixed):
    """Every call's pointer arguments in the repaired kernel: (line, callee, argument, text, roots,
    whether a pointer offset or a put/get size reads memory), and the source parameters of the
    warp-strided exchange loop."""
    kernel = next(node for node in ast.parse(fixed).body
                  if isinstance(node, ast.FunctionDef) and node.name == KERNEL)
    pointers = {name for name, _ in SIGNATURE["pointers"]}
    roots = {name: {name} for name in pointers}
    loaded = set()  # names bound to a value derived from a memory read
    sites, sources = [], set()

    def ptr_roots(expr):
        """Pointer parameters `expr` is derived from; a pointer anywhere but pointer +/- offset or
        `x if c else y` is refused, so no access escapes the enumeration."""
        if isinstance(expr, ast.Name):
            return set(roots.get(expr.id, ()))
        if isinstance(expr, ast.BinOp):
            left, right = ptr_roots(expr.left), ptr_roots(expr.right)
            if left and right:
                raise ValueError(f"P10 enumeration: pointer arithmetic mixes parameters: {ast.unparse(expr)}")
            if right and not isinstance(expr.op, ast.Add) or left and not isinstance(expr.op, (ast.Add, ast.Sub)):
                raise ValueError(f"P10 enumeration: unsupported pointer arithmetic: {ast.unparse(expr)}")
            return left | right
        if isinstance(expr, ast.IfExp):
            if ptr_roots(expr.test):
                raise ValueError(f"P10 enumeration: pointer in a condition: {ast.unparse(expr)}")
            return ptr_roots(expr.body) | ptr_roots(expr.orelse)
        if isinstance(expr, ast.Call):
            return set()  # its own site; a call's result is data, not a pointer
        if isinstance(expr, ast.Attribute) and ".dtype" in ast.unparse(expr):
            return set()  # a type query (L121-L122), not an access
        if any(roots.get(n.id) for n in ast.walk(expr) if isinstance(n, ast.Name)):
            raise ValueError(f"P10 enumeration: unclassified pointer use: {ast.unparse(expr)}")
        return set()

    def reads(expr):
        return any(isinstance(n, ast.Name) and n.id in loaded or isinstance(n, ast.Call)
                   and ast.unparse(n.func) not in PURE_CALLS for n in ast.walk(expr))

    def visit_expr(expr):
        for call in [n for n in ast.walk(expr) if isinstance(n, ast.Call)]:
            callee = ast.unparse(call.func)
            ptr_roots(call.func)
            args = [(str(i), a) for i, a in enumerate(call.args)] + [(k.arg, k.value) for k in call.keywords]
            size_read = ("putmem" in callee or "getmem" in callee) and len(call.args) > 2 and reads(call.args[2])
            for key, arg in args:
                found = ptr_roots(arg)
                if found:
                    sites.append((call.lineno, callee, key, ast.unparse(arg), frozenset(found),
                                  reads(arg) or size_read))

    def unbind(target, read=False):
        for name in [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]:
            if roots.get(name):
                raise ValueError(f"P10 enumeration: a pointer name rebound as an index: {name}")
            roots[name] = set()  # a loop or region index is a scalar
            (loaded.add if read else loaded.discard)(name)

    def scalar(expr, where):
        if ptr_roots(expr):
            raise ValueError(f"P10 enumeration: pointer in a {where}: {ast.unparse(expr)}")

    def visit(stmts, nested=False):
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                visit_expr(stmt.value)
                found, read = ptr_roots(stmt.value), reads(stmt.value)
                for target in stmt.targets:
                    for name in [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]:
                        if nested and (found or roots.get(name)):
                            raise ValueError(f"P10 enumeration: pointer binding inside a block: {name}")
                        roots[name] = found  # a rebinding replaces the root (reading 4, rebinding item)
                        (loaded.add if read else loaded.discard)(name)
            elif isinstance(stmt, ast.For):
                visit_expr(stmt.iter)
                scalar(stmt.iter, "loop iterator")
                unbind(stmt.target, reads(stmt.iter))
                if ast.unparse(stmt.iter) == P10_EXCHANGE_LOOP:
                    for call in walk_calls(stmt, "libshmem_device.putmem_signal_nbi_warp"):
                        sources.update(ptr_roots(call.args[1]))
                    if any(ast.unparse(c.func) not in ("libshmem_device.putmem_signal_nbi_warp", "range")
                           for c in ast.walk(stmt) if isinstance(c, ast.Call)):
                        raise ValueError("P10 enumeration: another call in the exchange loop")
                visit(stmt.body, True)
            elif isinstance(stmt, ast.If):
                visit_expr(stmt.test)
                scalar(stmt.test, "condition")
                visit(stmt.body, True)
                visit(stmt.orelse, True)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    visit_expr(item.context_expr)
                    scalar(item.context_expr, "region context")
                    if item.optional_vars is not None:
                        unbind(item.optional_vars)
                visit(stmt.body, True)
            elif isinstance(stmt, ast.Expr):
                visit_expr(stmt.value)
            elif not isinstance(stmt, ast.Pass):
                raise ValueError(f"P10 enumeration: unhandled statement at line {stmt.lineno}")

    if any(isinstance(n, ast.NamedExpr) for n in ast.walk(kernel)):
        raise ValueError("P10 enumeration: assignment expression")
    visit(kernel.body)
    return sites, sources


def check_p10(fixed):
    """P10 enumeration: the exchange loop's source parameters, every access through them (none with
    an offset read from memory), and the accesses P11 bounds are exactly the listed ones."""
    sites, sources = p10_enumerate(fixed)
    if sources != P10_SOURCE_PARAMS:
        raise ValueError(f"P10: exchange-loop source parameters differ: {sorted(sources)}")
    through = [s for s in sites if s[4] & P10_SOURCE_PARAMS]
    if any(s[5] for s in through):
        raise ValueError("P10: an access through a source parameter has an offset read from memory")
    found = sorted((callee, key, text, tuple(sorted(roots))) for _, callee, key, text, roots, _ in through)
    if [site[:3] for site in found] != [site[:3] for site in P10_ACCESSES]:
        raise ValueError("P10: unlisted access through a source parameter")
    if found != P10_ACCESSES:
        raise ValueError("P10: a listed access is derived from other source parameters")
    calls = {}
    for line, callee, _, _, found, read in sites:
        if read:
            calls.setdefault((line, callee), set()).update(found)
    if sorted((callee, tuple(sorted(found))) for (_, callee), found in calls.items()) != P11_ACCESSES:
        raise ValueError("P11: the accesses with an offset or size read from memory differ from the listed ones")
    return through, sorted(calls)


def p10_controls(fixed):
    """Each mutation is refused: an extra access through a source parameter, a source-parameter
    offset read from memory (by ld and by ld_acquire), pointer arithmetic that mixes two parameters,
    a pointer bound in a branch, a walrus binding, L133 rebound to the other source parameter, and
    another call in the exchange loop."""
    load = "                per_node_off_val = ld(per_node_offsets + tgt_rank * num_expert_per_rank + eid)\n"
    split_id = ("                split_id = tgt_rank * num_expert_per_rank + eid if rank_in_row "
                "else eid * world_size + tgt_rank\n")
    exchange = "                tgt_rank,\n            )\n    else:\n"
    cases = [
        (fixed.replace(load, load + "                tl.store(in_offsets + split_id, 0)\n", 1),
         "unlisted access through a source parameter"),
        (fixed.replace(load, load + "                probe = ld(in_splits + split_val)\n", 1),
         "offset read from memory"),
        (fixed.replace(load, load + "                probe = ld(input + (in_splits - input))\n", 1),
         "mixes parameters"),
        # M1: a pointer bound in both arms of a branch (only one arm's binding would survive a linear walk).
        (fixed.replace(load, load + "                if rank_in_row:\n                    alias = in_splits\n"
                       "                else:\n                    alias = input\n"
                       "                probe = ld(alias + 0)\n", 1), "pointer binding inside a block"),
        # M4: a walrus binding.
        (fixed.replace(load, load + "                probe = ld((alias := in_offsets) + 1)\n", 1),
         "assignment expression"),
        # M5: the split index read with ld_acquire, which the listed text does not show.
        (fixed.replace(split_id, "                split_id = ld_acquire(recv_splits + idx)\n", 1),
         "offset read from memory"),
        # M6: L133 rebound to the other source parameter; the listed texts stay the same.
        (fixed.replace("    per_node_offsets = trans_in_splits_offsets + nsplits\n",
                       "    per_node_offsets = in_splits_offsets + nsplits\n", 1),
         "derived from other source parameters"),
        # M7: another put in the exchange loop.
        (fixed.replace(exchange, "                tgt_rank,\n            )\n"
                       "            libshmem_device.putmem_nbi_warp(recv_splits + 0, out_splits + 0, 4, tgt_rank)\n"
                       "    else:\n", 1), "another call in the exchange loop"),
    ]
    for text, reason in cases:
        if text == fixed or not rejected(lambda: check_p10(text), reason):
            raise AssertionError(f"P10 control accepted: {reason}")
    return len(cases)


def verify_fixed(original, fixed, fixture, fixed_fixture, lean):
    header, body = split_header(fixed)
    pinned_header, pinned = split_header(original)
    if header != [pinned_header[0], pinned_header[1], f"# Changes: {FIXED_CHANGES}"]:
        raise ValueError("repaired source header differs")
    if body != apply_repairs(pinned):
        raise ValueError("repaired source differs from the listed repairs")
    fixture_header, fixture_body = split_header(fixture)
    if split_header(fixed_fixture) != ([*fixture_header[:2], f"-- Changes: {FIXED_FIXTURE_CHANGES}"],
                                       enable_reading4(enable_reading3(enable_reading_b5(enable_root_form(apply_repairs(fixture_body, host=False)))))):
        raise ValueError("repaired quotation differs from the listed repairs")
    verify_repair_semantics(body)
    verify_host(body)
    check_launch(body, fixed_fixture, root_form=True)
    return check(body, lean + "\n" + fixed_fixture, KERNEL, KERNEL, "interNodeSignature", SIGNATURE)


def rejected(action, reason):
    try:
        action()
    except ValueError as error:
        return reason in str(error)
    return False


def repair_controls(original, fixed, fixture, fixed_fixture, lean):
    """One reverted-repair control per change, four mutations, two for P8 and two for the pin."""
    pinned = split_header(original)[1]
    reasons = {"C1": "follow the issuer's quiet", "C2": "pushing thread's quiet", "C3": "poll remains",
               "C4": "per-node data word", "C5": "follow the issuer's quiet", "C6": "poll remains",
               "C7": "follow the issuer's quiet", "C8": "zeroed by signal_op SET",
               "C9": "names differ", "C10": "size and relay offset", "C11": "expected one signal on fwd_signal",
               "C12": "own forward words", "C13": "own forward slots", "C14": "own metadata word",
               "C15": "CAS barrier must be deleted", "C16": "token-count branch must be followed immediately",
               "H1": "descriptor region",
               "H2": "forward slots differ"}
    for name, *_ in REPAIRS:
        check_ = verify_host if name in HOST else verify_repair_semantics
        if not rejected(lambda: check_(apply_repairs(pinned, skip=name)), reasons[name]):
            raise AssertionError(f"{name} reverted was accepted")
    body = split_header(fixed)[1]
    loop = "            for idx in range(pid - 1, splits_per_node, num_pid - 1):\n"
    pull = "            store_offset_val = ld(out_source_offset + split_id)\n"
    # M6 and M6b put the removed `offs` back before the C8 branch, with a clear through it.
    ZERO_BRANCH = "        if thread_idx == 0:\n            for zero_word in range(1 + nnodes):\n"
    fwd_quiet = "                )\n        libshmem_device.quiet()\n        __syncthreads()\n        if thread_idx == 0:\n"
    # M7-M8 (owner list 18 item 1d) put work into C8's window; M9 (item 1e) into C11's.
    zero_window = ZERO_WINDOW + "        last_stage"
    mutations = [
        # M1: C2's quiet moved before the push loop, so the puts are no longer completed before the signal.
        ("M1", body.replace('            membar(scope="gl")\n            libshmem_device.quiet()\n',
                            '            membar(scope="gl")\n', 1).replace(loop, "            libshmem_device.quiet()\n" + loop, 1),
         "pushing thread's quiet"),
        # M2: a plain acquire spin in the reader without ld_acquire or symm_at.
        ("M2", body.replace(pull, "            while ld(per_node_data_signal + src_node, scope='sys', semantic='acquire')"
                                  " < num_push_pids:\n                pass\n" + pull, 1), "poll remains"),
        # M3: the relay's forward signal before its quiet (LIT-c06 without the quiet).
        ("M3", body.replace(fwd_quiet, "                )\n        __syncthreads()\n        if thread_idx == 0:\n", 1),
         "SET signal"),
        # M4: the reader gets from the relay's transfer_buffer again, source and PE (the LIT-c10 third-rank read).
        ("M4", body.replace(FWD_GET, PULL_SOURCE, 1), "own forward slots"),
        # M5, M6 (owner 2026-12-11, #1451 Q-a (b)): a copy that keeps the L272 call,
        # and a copy that keeps the CAS words' masked clear.
        ("M5", body.replace(QUIET + GRID + '    membar(scope="sys")\n', CAS + QUIET + GRID + '    membar(scope="sys")\n', 1),
         "CAS barrier must be deleted"),
        ("M6", body.replace(ZERO_BRANCH, PAD_OFFS + CAS_CLEAR + ZERO_BRANCH, 1),
         "zeroed by signal_op SET"),
        # M6b: the same clear through the alias `intra_barrier_signal` (delta review of #1451).
        ("M6b", body.replace(ZERO_BRANCH, PAD_OFFS
                             + "        tl.store(intra_barrier_signal + offs, 0, mask=offs < local_world_size)\n"
                             + ZERO_BRANCH, 1),
         "zeroed by signal_op SET"),
        # M7: a data-dependent branch between the zeroing branch and its quiet.
        ("M7", body.replace(zero_window, "        if ld(in_splits) > 0:\n            tl.store(send_recv_num_tokens, 0)\n"
                            + zero_window, 1), "zeroed by signal_op SET"),
        # M8: an ordinary write by thread 0 between the quiet and the CTA barrier.
        ("M8", body.replace(zero_window, zero_window.replace(
            "        __syncthreads()\n", "        if thread_idx == 0:\n            tl.store(send_recv_num_tokens, 0)\n"
            "        __syncthreads()\n"), 1), "zeroed by signal_op SET"),
        # M9: a scalar binding after the forward signal, inside CTA 0's block (before the quiet outside it).
        ("M9", body.replace(FORWARD, FORWARD + "        fwd_done = 1\n", 1), "followed immediately by the issuer's quiet"),
        # M10 (delta pre-review R1): CTA 0 reads a token count after C16's barrier, so C16 would
        # order more than thread 0's own stores; the disjointness check refuses it.
        ("M10", body.replace("        __syncthreads()\n        for relay_src_node in range(nnodes):\n",
                             "        __syncthreads()\n        tokens_probe = ld(send_recv_num_tokens + stage * 2)\n"
                             "        for relay_src_node in range(nnodes):\n", 1),
         "may name send_recv_num_tokens"),
    ]
    for label, text, reason in mutations:
        if text == body or not rejected(lambda: verify_repair_semantics(text), reason):
            raise AssertionError(f"{label} was accepted")
    # M5 and M6 as whole files: the exact-diff check also refuses them.
    header = "\n".join(split_header(fixed)[0]) + "\n"
    for label, text, _ in mutations[4:6]:
        if not rejected(lambda: verify_fixed(original, header + text, fixture, fixed_fixture, lean), "listed repairs"):
            raise AssertionError(f"{label} file copy was accepted")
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
    # N1 reverted at one site: the exact-diff check refuses the file.
    uncast = fixed.replace(f"ld(in_offsets + {CAST}, ", "ld(in_offsets + nsplits - 1, ", 1)
    if uncast == fixed or not rejected(lambda: verify_fixed(original, uncast, fixture, fixed_fixture, lean),
                                       "listed repairs"):
        raise AssertionError("N1 reverted was accepted")
    # N2 reverted: the L164 rebinding is back; the exact-diff check refuses it.
    rebound = fixed.replace("in_splits if rank_in_row else trans_in_splits\n", "in_splits\n", 1)
    if rebound == fixed or not rejected(lambda: verify_fixed(original, rebound, fixture, fixed_fixture, lean),
                                        "listed repairs"):
        raise AssertionError("N2 reverted was accepted")
    stray = fixed.replace("num_push_pids = num_pid - 1", "num_push_pids = num_pid", 1)
    short = fixed_fixture.replace(QUIET + GRID + "    if pid == 0:\n", GRID + "    if pid == 0:\n", 1)
    if (stray == fixed or short == fixed_fixture
            or not rejected(lambda: verify_fixed(original, stray, fixture, fixed_fixture, lean), "listed repairs")
            or not rejected(lambda: verify_fixed(original, fixed, fixture, short, lean), "quotation differs")):
        raise AssertionError("unlisted source edit or incomplete quotation was accepted")
    return len(REPAIRS) + len(mutations) + 2 + len(controls) + 2 + len(NON_REPAIRS)


def extract_triton_slice(lean_text, name):
    """Extract the Python source inside `def <name> ... triton { ... }` from a Lean module."""
    pattern = rf"\bdef {re.escape(name)}\b[\s\S]*?\btriton \{{\n([\s\S]*?)\n  \}}"
    match = re.search(pattern, lean_text)
    if not match:
        raise ValueError(f"slice {name} not found in Lean file")
    lines = match.group(1).splitlines()
    non_empty = [line for line in lines if line.strip()]
    indent = min(len(line) - len(line.lstrip()) for line in non_empty)
    return "\n".join(line[indent:] if line.strip() else "" for line in lines)


def unparse_stmts(stmts):
    return [ast.unparse(s) for s in stmts]


def check_repaired_slices(fixed, cuts_lean, neg_lean):
    """Verify every compiled repaired slice in Proofs/RepairedSourceCuts.lean (and the C2
    negative-control slice in Proofs/RepairedSourceNegative.lean) against the AST of
    all_to_all_vdev_2d_offset_inter_node_fixed.py (#1534)."""
    body = kernel_body(split_header(fixed)[1])
    for match in re.finditer(r"\btriton \{\n([\s\S]*?)\n  \}", cuts_lean):
        if "barrier_all_intra_node_atomic_cas_block" in match.group(1):
            raise ValueError("C15 violated: triton slice in RepairedSourceCuts.lean calls intra-node CAS barrier")

    def slice_stmts(lean_text, name):
        return ast.parse(extract_triton_slice(lean_text, name)).body

    # Locate the repaired blocks in the fixed Python AST.
    setup = next(s for s in body if isinstance(s, ast.If) and ast.unparse(s.test) == "pid == 0"
                 and any(is_call(t, "libshmem_device.barrier_all_block") for t in s.body))
    zero_if = next(s for s in setup.body if isinstance(s, ast.If) and ast.unparse(s.test) == "thread_idx == 0")
    pe_idx = next(i for i, t in enumerate(setup.body) if is_call(t, "libshmem_device.barrier_all_block"))
    grids = [i for i, stmt in enumerate(body) if is_call(stmt, "barrier_on_this_grid")]
    exch_if = next(s for s in body if isinstance(s, ast.If) and ast.unparse(s.test) == "pid == 0"
                   and walk_calls(s, "libshmem_device.putmem_signal_nbi_warp"))
    cta0 = next(s for s in body if isinstance(s, ast.If) and ast.unparse(s.test) == "pid == 0"
                and any(ast.unparse(c.args[0]).startswith("send_recv_num_tokens") for c in walk_calls(s, "st")))
    c4_idx = next(i for i, t in enumerate(cta0.body)
                  if is_wait_loop(t, "range(nnodes)", "per_node_data_signal",
                                  "libshmem_device.NVSHMEM_CMP_GE", "num_pid - 1"))
    pull_idx = next(i for i, s in enumerate(body)
                    if isinstance(s, ast.For) and walk_calls(s, "libshmem_device.getmem_block"))

    # Helper to normalize explicitly documented single-slice alias/route specializations.
    def norm_src(text, subs=()):
        for old, new in subs:
            text = text.replace(old, new)
        return ast.unparse(ast.parse(text))

    # 1. c8ZeroSlice: C8 thread-0 signal_op SET loops (fixed L147-150)
    c8_s = unparse_stmts(slice_stmts(cuts_lean, "c8ZeroSlice"))[-2:]
    if c8_s != unparse_stmts(zero_if.body):
        raise ValueError("c8ZeroSlice does not match fixed C8 signal_op SET loops")

    # 2. openPeBarSlice: C8 quiet + opening PE barrier (fixed L150, L154). Between them stand
    # exactly C8's CTA barrier and the local stage reset (#1621); the slice leaves them out, as
    # c11QuietSignalSlice leaves out C11's CTA barrier.
    q_idx = setup.body.index(zero_if) + 1
    if unparse_stmts(slice_stmts(cuts_lean, "openPeBarSlice")) != unparse_stmts([setup.body[q_idx], setup.body[pe_idx]]):
        raise ValueError("openPeBarSlice does not match fixed L150, L154")
    if unparse_stmts(setup.body[q_idx + 1:pe_idx]) != [
            "__syncthreads()", "last_stage = (stage + total_stages - 1) % total_stages",
            "tl.store(send_recv_num_tokens + last_stage * 2 + tl.arange(0, 2), -1)"]:
        raise ValueError("openPeBarSlice: fixed L151-153 between C8's quiet and the PE barrier changed")

    # 3. gr1Slice: C1 quiet + GR1 (cooperative True) + membar("gl") (fixed L190-192)
    gr1_src = [norm_src(ast.unparse(s), [("launch_cooperative_grid", "True")])
               for s in body[grids[0] - 1:grids[0] + 2]]
    if unparse_stmts(slice_stmts(cuts_lean, "gr1Slice")) != gr1_src:
        raise ValueError("gr1Slice does not match fixed L190-192")

    # 4. metaExchangeSlice: warp putmem_signal_nbi_warp loop (fixed L197-215)
    meta_src = norm_src(ast.unparse(exch_if.body[0]), [
        ("recv_splits +", "recv_splits_offsets +"),
        ("rank_major_in_splits +", "in_splits_offsets +"),
        ("exchange_meta_signal", "signal_pad"),
    ])
    if ast.unparse(slice_stmts(cuts_lean, "metaExchangeSlice")[-1]) != meta_src:
        raise ValueError("metaExchangeSlice does not match fixed L197-215")

    # 5. hop1PutSlice: Hop-1 putmem_nbi_block + C10 descriptor puts (fixed L217-238, rank_in_row=True, 2 CTAs/PE)
    push_loop = exch_if.orelse[0]
    push_head_body = ast.fix_missing_locations(ast.For(
        target=push_loop.target, iter=push_loop.iter,
        body=push_loop.body[:3], orelse=[],
    ))
    hop1_src = norm_src(ast.unparse(push_head_body), [
        ("range(pid - 1, splits_per_node, num_pid - 1)", "range(splits_per_node)"),
        ("tgt_rank * num_expert_per_rank + eid if rank_in_row else eid * world_size + tgt_rank",
         "tgt_rank * num_expert_per_rank + eid"),
    ])
    if ast.unparse(slice_stmts(cuts_lean, "hop1PutSlice")[-1]) != hop1_src:
        raise ValueError("hop1PutSlice does not match fixed L217-238")

    # 6. hop1PushTailSlice: C2 membar("gl") + quiet + fence + signal_op ADD 1 (fixed L239-249)
    tail_src_stmts = [push_loop.body[3], push_loop.body[4], push_loop.body[6], push_loop.body[7].body[0]]
    tail_slice = unparse_stmts(slice_stmts(cuts_lean, "hop1PushTailSlice"))[-4:]
    if tail_slice != unparse_stmts(tail_src_stmts):
        raise ValueError("hop1PushTailSlice does not match fixed C2 push tail L239-249")

    # 7. c3MetaWaitSlice: C3 signal_wait_until EQ 2 * world_size (fixed L254)
    c3_src = norm_src(ast.unparse(cta0.body[0]), [("exchange_meta_signal", "signal_pad")])
    if ast.unparse(slice_stmts(cuts_lean, "c3MetaWaitSlice")[-1]) != c3_src:
        raise ValueError("c3MetaWaitSlice does not match fixed C3 wait L254")

    # 8. c4RelayWaitSlice: C4 relay wait loop (fixed L289-290)
    if ast.unparse(slice_stmts(cuts_lean, "c4RelayWaitSlice")[-1]) != ast.unparse(cta0.body[c4_idx]):
        raise ValueError("c4RelayWaitSlice does not match fixed C4 relay wait loop L289-290")

    # 9. c11FwdPutSlice: C11 Hop-2 put loop (fixed L291-301)
    if ast.unparse(slice_stmts(cuts_lean, "c11FwdPutSlice")[-1]) != ast.unparse(cta0.body[c4_idx + 1]):
        raise ValueError("c11FwdPutSlice does not match fixed C11 forward put loop L291-301")

    # 10. c11QuietSignalSlice: C11 quiet + fwd_signal SET 1 loop (fixed L302-311)
    c11_qs_src = unparse_stmts([cta0.body[c4_idx + 2], cta0.body[c4_idx + 4].body[0]])
    if unparse_stmts(slice_stmts(cuts_lean, "c11QuietSignalSlice"))[-2:] != c11_qs_src:
        raise ValueError("c11QuietSignalSlice does not match fixed C11 quiet+signal L302-311")

    # 11. gr2Slice: C5 quiet + GR2 (cooperative True) + membar("sys") (fixed L312-314)
    gr2_src = [norm_src(ast.unparse(s), [("launch_cooperative_grid", "True")])
               for s in body[grids[1] - 1:grids[1] + 2]]
    if unparse_stmts(slice_stmts(cuts_lean, "gr2Slice")) != gr2_src:
        raise ValueError("gr2Slice does not match fixed L312-314")

    # 12. c12C14WaitsSlice: C12 fwd_signal waits + C14 metadata wait (fixed L318-320)
    c12_c14_src = [
        ast.unparse(body[pull_idx - 3]),
        norm_src(ast.unparse(body[pull_idx - 2]), [("exchange_meta_signal", "signal_pad")]),
    ]
    if unparse_stmts(slice_stmts(cuts_lean, "c12C14WaitsSlice"))[-2:] != c12_c14_src:
        raise ValueError("c12C14WaitsSlice does not match fixed C12/C14 waits L318-320")

    # 13. c13PullSlice: C13 own-rank getmem_block loop (fixed L322-341, rank_in_row=True)
    pull_loop = body[pull_idx]
    inner = pull_loop.body[1]
    inner_clean = ast.For(
        target=inner.target, iter=inner.iter,
        body=[s for s in inner.body if not (isinstance(s, ast.Assign)
              and ast.unparse(s.targets[0]) == "tgt_transfer_rank")],
        orelse=[],
    )
    pull_clean = ast.fix_missing_locations(ast.For(target=pull_loop.target, iter=pull_loop.iter,
                         body=[pull_loop.body[0], inner_clean], orelse=[]))
    c13_src = norm_src(ast.unparse(pull_clean), [
        ("eid * world_size + tgt_rank if rank_in_row else tgt_rank * num_expert_per_rank + eid",
         "eid * world_size + tgt_rank"),
    ])
    if ast.unparse(slice_stmts(cuts_lean, "c13PullSlice")[-1]) != c13_src:
        raise ValueError("c13PullSlice does not match fixed C13 pull loop L322-341")

    # 14. closeBarSlice: C7 quiet + GR3 (cooperative True) + closing PE barrier (fixed L345-348)
    close_src = [norm_src(ast.unparse(s), [("launch_cooperative_grid", "True")])
                 for s in body[grids[2] - 1:grids[2] + 2]]
    if unparse_stmts(slice_stmts(cuts_lean, "closeBarSlice"))[-3:] != close_src:
        raise ValueError("closeBarSlice does not match fixed L345-348")

    # Negative-control slice: hop1PushTailNoQuietSlice equals hop1PushTailSlice minus strictly quiet().
    pos_tail = unparse_stmts(slice_stmts(cuts_lean, "hop1PushTailSlice"))
    neg_tail = unparse_stmts(slice_stmts(neg_lean, "hop1PushTailNoQuietSlice"))
    expected_neg = [s for s in pos_tail if s != "libshmem_device.quiet()"]
    if len(expected_neg) != len(pos_tail) - 1 or neg_tail != expected_neg:
        raise ValueError("hop1PushTailNoQuietSlice must equal hop1PushTailSlice minus strictly quiet()")
    return 14


READING3_QUOTES = (
    # (test declaration, C8 or C11 block of the fixed source; each must occur once)
    ("r3C8Repaired", r"    if pid == 0:\n        if thread_idx == 0:\n            for zero_word in range\(1 \+ nnodes\):\n"
                     r"(?:.*\n)*?        __syncthreads\(\)\n"),
    ("r3C11Repaired", r"        libshmem_device\.quiet\(\)\n        __syncthreads\(\)\n        if thread_idx == 0:\n"
                      r"            for fwd_local_rank in range\(local_world_size\):\n(?:.*\n)*?"
                      r"    barrier_on_this_grid\(grid_barrier_signal, launch_cooperative_grid\)\n"),
)


def check_reading3_quotes(fixed, tests_lean):
    """The accepted A13 reading 3 tests quote the fixed C8 and C11 blocks verbatim (owner list 19)."""
    lines = []
    for name, pattern in READING3_QUOTES:
        found = list(re.finditer(pattern, fixed))
        if len(found) != 1:
            raise ValueError(f"{name}: expected one block in the fixed source, found {len(found)}")
        block = found[0].group(0)
        match = re.search(rf"\bdef {name}\b[\s\S]*?\btriton \{{\n([\s\S]*?)\n  \}}", tests_lean)
        if not match or block not in match.group(1) + "\n":
            raise ValueError(f"{name}: the test no longer quotes the fixed block verbatim")
        first = fixed.count("\n", 0, found[0].start()) + 1
        lines.append(f"{name} L{first}-L{first + block.count(chr(10)) - 1}")
    # Control: a changed C11 loop header in the source must fail the pin.
    changed = fixed.replace("for fwd_local_rank in range(local_world_size):", "for fwd_local_rank in range(nnodes):", 1)
    if changed == fixed or not rejected(lambda: check_reading3_quotes(changed, tests_lean), "r3C11Repaired"):
        raise AssertionError("reading-3 quote control accepted: C11 loop header changed")
    return lines


def repaired_slice_controls(fixed, cuts_lean, neg_lean):
    """Four rejection controls on check_repaired_slices."""
    no_c11_quiet = cuts_lean.replace("    libshmem_device.quiet()\n    for fwd_local_rank",
                                     "    for fwd_local_rank", 1)
    no_c4_wait = cuts_lean.replace(
        "        libshmem_device.signal_wait_until(per_node_data_signal + relay_src_node, "
        "libshmem_device.NVSHMEM_CMP_GE, num_pid - 1)\n",
        "        membar(scope=\"sys\")\n", 1)
    kept_c2_quiet = neg_lean.replace(
        "    membar(scope=\"gl\")\n    libshmem_device.fence()\n",
        "    membar(scope=\"gl\")\n    libshmem_device.quiet()\n    libshmem_device.fence()\n", 1)
    cases = [
        ("drop C11 quiet from c11QuietSignalSlice", no_c11_quiet, neg_lean, "c11QuietSignalSlice"),
        ("replace C4 wait in c4RelayWaitSlice", no_c4_wait, neg_lean, "c4RelayWaitSlice"),
        ("keep C2 quiet in hop1PushTailNoQuietSlice", cuts_lean, kept_c2_quiet, "hop1PushTailNoQuietSlice"),
    ]
    for label, c_text, n_text, reason in cases:
        if (c_text == cuts_lean and n_text == neg_lean) or not rejected(
            lambda: check_repaired_slices(fixed, c_text, n_text), reason
        ):
            raise AssertionError(f"repaired-slice control accepted: {label}")
    # C8 in its order before #1621: the stage reset, then quiet directly before the PE barrier.
    old_c8 = fixed.replace(
        "        libshmem_device.quiet()\n        __syncthreads()\n"
        "        last_stage = (stage + total_stages - 1) % total_stages\n"
        "        tl.store(send_recv_num_tokens + last_stage * 2 + tl.arange(0, 2), -1)\n",
        "        last_stage = (stage + total_stages - 1) % total_stages\n"
        "        tl.store(send_recv_num_tokens + last_stage * 2 + tl.arange(0, 2), -1)\n"
        "        libshmem_device.quiet()\n", 1)
    if old_c8 == fixed or not rejected(lambda: check_repaired_slices(old_c8, cuts_lean, neg_lean), "openPeBarSlice"):
        raise AssertionError("repaired-slice control accepted: C8 quiet after the stage reset")
    return len(cases) + 1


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
    check_l170(source)
    from scripts.bench.check_inter_node_refusals import check_specialized
    check_specialized(source, lean, fixture)

    helpers = ROOT / "VeriTile/Dist/Frontend/TritonExt/ProcedureHelpers.lean"
    transpose = check_source_procedure(source, helpers.read_text(), "transpose_kernel", "transpose", [])
    if "abbrev transposeSource := VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers.transpose\n" not in lean:
        raise ValueError("transposeSource no longer references the checked shared procedure")
    print(f"Inter-node MoE: {result['statements']} top-level kernel statements match the pin.")
    print(f"Transpose: {transpose['statements']} top-level statements match the shared source procedure.")
    print(f"Launch: {len(LAUNCH_BINDINGS)} bindings, parameter order, defaults and grid setup match.")
    print("Isolated Lean source probe: expected profiler-flag refusal (ENABLE_PROFILING must be false).")
    print("L165-L174 client: both rank_in_row routes elaborate; L170/L171 arm swap = other route; "
          "true route = world_size, num_expert_per_rank; runtime L170 condition refused.")

    original = (HERE / f"{HERE.name}.py").read_text()
    fixed = (HERE / f"{HERE.name}_fixed.py").read_text()
    fixed_fixture = (HERE / "SourceCasesFixed.lean.in").read_text()
    repaired = verify_fixed(original, fixed, fixture, fixed_fixture, lean)
    controls = repair_controls(original, fixed, fixture, fixed_fixture, lean)
    check_segments(split_header(fixed)[1])
    segment_ctl = segment_controls(fixed)
    check_fixed_module((HERE / "SourceCasesFixed.lean.in").read_bytes(), (HERE / "SourceCasesFixed.lean").read_bytes())
    module_controls = fixed_module_controls((HERE / "SourceCasesFixed.lean.in").read_bytes())
    read_fixed_module()
    check_reading4_control(fixed)
    check_reading_b5_control(fixed)
    launch_controls = reading4_controls(fixed)
    p10_through, p11_calls = check_p10(fixed)
    p10_ctl = p10_controls(fixed)
    root_controls = root_form_controls(fixed, fixed_fixture)
    print(f"Repaired source: {len(REPAIRS)} listed repairs, {repaired['statements']} top-level statements match "
          f"the repaired quotation; launch ABI unchanged; quiet before every grid rendezvous and every signal, "
          f"SHMEM-family waits, signal words zeroed by SET with a quiet and a CTA barrier right after, the relay forwards after its own wait, the reader waits "
          f"on its own words and reads its own memory, metadata read only after the wait (P8); host buffers grown; "
          f"no L272 CAS barrier and no plain store to a signal word (C15); a CTA barrier right after thread 0's "
          f"token-count branch (C16).")
    print(f"Non-repair changes: {len(NON_REPAIRS)} listed, not defect fixes: "
          + "; ".join(f"{name} ({where})" for name, where, _ in NON_REPAIRS)
          + " (N1: explicit int32 cast of nsplits in `p + nsplits - 1`; N2: constexpr table choice at L137 "
            "instead of the L155 runtime-arm rebinding) for the front end (#1534); program unchanged.")
    print(f"Repair controls: {controls} rejected (each repair reverted, mutations M1-M6 and M6b, "
          f"M7-M9 (work in the C8 and C11 windows), M10 (a later read of send_recv_num_tokens), M5/M6 also as whole files, 2 early metadata reads, an unlisted edit, a quotation without C7, N1 and N2 reverted).")
    print(f"Reading 4 cover condition (i): constexpr num_warps declared once, launch num_warps=32 once, "
          f"no warp specialization; {launch_controls} launch mutations refused; the positive control in "
          f"{READING4_TEST.relative_to(ROOT)} quotes fixed L195-L214 verbatim.")
    print(f"Reading 4 cover condition (iii), P10 enumeration (#1792): source parameters "
          f"{', '.join(sorted(P10_SOURCE_PARAMS))} of the exchange loop (fixed L196-L214); "
          f"{len(p10_through)} accesses through them, as listed, none with an offset read from memory; "
          f"P11 bounds the {len(p11_calls)} calls with an offset or size read from split metadata "
          f"(fixed L{', L'.join(str(line) for line, _ in p11_calls)}); {p10_ctl} mutations refused. "
          f"That the accesses stay in range is not checked (P10 remains a launch premise).")
    print(f"Reading (b′): the positive control d3TokenCloser in {READINGB5_TEST.relative_to(ROOT)} quotes "
          f"fixed L268-L290 (the D2 scan, the token-count branch, C16 and the relay wait) verbatim.")
    print(f"Launch premise: {len(SEGMENTS)} metadata slices of split_meta_buf, send_data and transfer_buffer "
          f"bound once as pinned (fixed L403-L407, L420-L422); {segment_ctl} host mutations refused.")
    print(f"Root form: {', '.join(name for name, _ in ROOT_LETS)} as root lets ({', '.join(v for _, v in ROOT_LETS)}), "
          f"{ROOT_PREMISE}, maxHeartbeats 240000000; {root_controls} parameter-drift controls refused.")
    print(f"Repaired Lean module: SourceCasesFixed.lean is SourceCasesFixed.lean.in byte for byte "
          f"({module_controls} one-byte drift control refused); Lake built it from that text without errors "
          f"(all four rank_in_row/has_input_off specializations) and its kernel is read from the module.")

    cuts_lean = (HERE / "Proofs/RepairedSourceCuts.lean").read_text()
    neg_lean = (HERE / "Proofs/RepairedSourceNegative.lean").read_text()
    slice_count = check_repaired_slices(fixed, cuts_lean, neg_lean)
    slice_controls = repaired_slice_controls(fixed, cuts_lean, neg_lean)
    print(f"Compiled repaired slices (#1534): {slice_count} compiled slices (11 verbatim + 3 specialized) in Proofs/RepairedSourceCuts.lean "
          f"(plus C2 negative control hop1PushTailNoQuietSlice in Proofs/RepairedSourceNegative.lean) match "
          f"all_to_all_vdev_2d_offset_inter_node_fixed.py; {slice_controls} slice rejection controls rejected.")
    quotes = check_reading3_quotes(fixed, (ROOT / "tests/lean/dist/CheckedLaneScope.lean").read_text())
    print(f"A13 reading 3: accepted tests quote the fixed blocks verbatim ({', '.join(quotes)}); 1 control rejected.")


if __name__ == "__main__":
    main()
