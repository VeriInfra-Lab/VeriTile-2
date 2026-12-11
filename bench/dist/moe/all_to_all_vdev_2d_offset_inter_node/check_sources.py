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


def check_diagnostics(fixture):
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
    # Pin the exact message.
    expected = "profiler recording requires ENABLE_PROFILING=False"
    if returncode != 1 or errors != [expected]:
        raise ValueError(f"unexpected full-source results: {returncode}, {errors}")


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


if __name__ == "__main__":
    main()
