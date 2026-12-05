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


if __name__ == "__main__":
    main()
