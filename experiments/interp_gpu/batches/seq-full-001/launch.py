"""Launch the reviewed sequential specializations, without importing benchmark drivers."""
import ast
import hashlib
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SPECS = HERE.parents[1] / "specs"
BINDINGS = json.loads((HERE / "bindings.json").read_text())


def source(spec):
    entry = spec["kernel"]["source"]
    entries = [entry] if isinstance(entry, str) else entry
    paths, names = zip(*(item.split("::") for item in entries))
    if len(set(paths)) != 1 or not paths[0].startswith(("bench/examples/", "bench/tritonbench_g/")):
        raise ValueError("expected stages from one benchmark file")
    path = (ROOT / paths[0]).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("invalid source path")
    return path, names


def binding(key):
    record = BINDINGS[key]
    if not record["bound"]:
        raise ValueError(record["why"])
    raw = (SPECS / (key + ".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["spec_sha256"]:
        raise ValueError(f"{key}: changed launch specification")
    spec = json.loads(raw)
    path, names = source(spec)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["source_sha256"]:
        raise ValueError(f"{key}: changed kernel source")
    if key == "C2/streamk_matmul":
        names += ("reduce_streamk", "full_tiles")
    return spec, path, names, data


# Select only the pinned JITs and their dependencies. A whole-file import can
# start unrelated CUDA tests at module scope. The spec fixes specializations,
# so never run the outer autotuner or ask a heuristic for a different block.
IMPORTS = {
    "import triton", "import triton.language as tl", "from triton import language as tl",
    "from torch._inductor.runtime import triton_helpers",
    "from torch._inductor.runtime.triton_helpers import libdevice",
    "import math", "import torch", "import triton.language.extra.cuda.libdevice as libdevice",
    "from triton.language.extra.cuda import libdevice", "from triton.language.extra import libdevice",
    "from triton.language.extra.libdevice import tanh",
    "from triton.language.extra.cuda.libdevice import pow as _pow",
    "from triton.language.extra.cuda.libdevice import isfinited as _isfinited",
    "from triton.language.extra.cuda.libdevice import finitef as _finitef",
}


def definitions(path, data, names):
    tree = ast.parse(data, filename=str(path))
    declarations = {}
    for node in tree.body:
        if isinstance(node, ast.Try):
            node = node.body[0]
        if isinstance(node, (ast.Import, ast.ImportFrom)) and ast.unparse(node) in IMPORTS:
            alias = node.names[0]
            declarations[alias.asname or alias.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            value = node.value
            if (ast.unparse(value) in ("libdevice.tanh", "tl.uint_to_uniform_float")
                    or isinstance(value, ast.Call) and ast.unparse(value.func) == "tl.constexpr"
                    and all(isinstance(a, ast.Constant) for a in value.args)):
                declarations[ast.unparse(node.targets[0])] = node
        elif isinstance(node, ast.FunctionDef) and node.decorator_list:
            jit = node.decorator_list[-1]
            if ast.unparse(jit.func if isinstance(jit, ast.Call) else jit) == "triton.jit":
                node.decorator_list = [jit]
                declarations[node.name] = node
    pending = list(names)
    selected = {}
    while pending:
        name = pending.pop()
        if name not in selected:
            node = selected[name] = declarations[name]
            pending.extend(n.id for n in ast.walk(node)
                           if isinstance(n, ast.Name) and n.id in declarations)
    tree.body = sorted(selected.values(), key=lambda n: n.lineno)
    return tree


def load(path, data, names):
    tree = definitions(path, data, names)
    module = types.ModuleType("seq_full_" + path.stem)
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), "exec"), vars(module))
    return {name: getattr(module, name) for name in names}


def arguments(key, spec, buffers, launch):
    args = dict(spec["constexpr"])
    for arg in spec["arguments"]:
        args[arg["parameter"]] = buffers[arg["buffer"]] if "buffer" in arg else arg["value"]
    if key == "A2/ksoftmax_triton":
        if args["MASK_TYPE"] != 1:
            raise ValueError("expected qk mask")
        args["MASK_TYPE"] = "qk"
    if key == "A1/uniform_sampling":
        args["philox_seed"] = launch["philox_seed"]
    return args



def extra(key, spec, buffers, kernels, grid, kwargs):
    """Run the adapters specific to the registered example shapes, if any."""
    if key == "examples/FusedLayerNorm":
        import torch

        y = buffers["yReg"]
        if (grid != (2,) or kwargs["N"] != 4 or kwargs["rowStride"] != 5
                or tuple(y.shape) != (2, 4) or y.dtype != torch.bfloat16
                or tuple(buffers["xReg"].shape) != (2, 5)):
            raise ValueError("FusedLayerNorm requires two width-four rows at stride five")
        # Use the actual output sentinel as raw bits, including its NaN payload.
        bits = y.view(torch.int16)
        padded = bits[:, :1].expand(2, 5).contiguous()
        args = dict(kwargs, yReg=padded.view(torch.bfloat16))
        kernels["fusedLayerNormKernel"][grid](**args, enable_fp_fusion=False)
        if not torch.equal(padded[:, 4], bits[:, 0]):
            raise ValueError("FusedLayerNorm wrote row padding")
        bits.copy_(padded[:, :4])
    elif key == "examples/FusedSiLUUnfused":
        b = kwargs["blockSize"]
        kernels["silu_gate"][grid](buffers["xReg"], buffers["gateReg"], buffers["zReg"], b)
        kernels["silu_activation"][grid](buffers["zReg"], buffers["siluReg"], b)
        kernels["silu_residual"][grid](buffers["siluReg"], buffers["residualReg"], buffers["outReg"], b)
    elif key == "examples/FusedSwigluUnfused":
        opts = dict(spec["constexpr"], enable_fp_fusion=False)
        kernels["silu_step"][grid](buffers["X"], buffers["S"], **opts)
        kernels["mul_step"][grid](buffers["S"], buffers["Y"], buffers["OUT"], **opts)
    elif key in ("examples/HyperConnectionsDepthScalar", "examples/HyperConnectionsDepthDispatchScalar",
                 "examples/HyperConnectionsWidthDispatchScalar"):
        dispatch = {"S": 1, "T": 1, "D": 1, "numIters": 0} if "Dispatch" in key else {}
        if spec["constexpr"] != dispatch:
            raise ValueError("HyperConnections requires the scalar dispatch")
        args = {name: value for name, value in kwargs.items() if name not in dispatch}
        args["tau"] = float(args["tau"])
        kernels["scalarKernel"][grid](**args, enable_fp_fusion=False)
    elif key in ("examples/OnlineSoftmax", "examples/FusedSwiglu", "examples/Welford"):
        name = spec["kernel"]["source"].split("::")[1]
        kernels[name][grid](**kwargs, enable_fp_fusion=False)
    else:
        return False
    return True


def phase(key, spec, buffers, kernels, grid, kwargs):
    """The two ordered schedules in tests/interp/FamilyC2.lean:1254-1392."""
    if key == "C2/spinning_lock_reduction":
        # The two overlapping controls need an event-level scheduler. Only the
        # sequential entry admits the wrapper's producer then reducer order.
        if grid != (6,) or (kwargs["num_sms"], kwargs["k"]) != (6, 3):
            raise ValueError("unexpected spinning-lock schedule")
        for stage in (1, 2):
            kernels["spinning_lock_kernel"][grid](**kwargs, PHASE=stage)
        return True
    if key != "C2/streamk_matmul":
        return False

    import triton.language as tl

    # matmul._call(two_tiles=True) on 10x9x40 with 4x4x16 blocks.
    # Nine tiles, five in the stream wave. Its four programs cover
    # [0,4), [4,8), [8,12) and [12,15) of the 15 K iterations.
    if (grid != (4,) or (kwargs["M"], kwargs["N"], kwargs["K"]) != (10, 9, 40)
            or spec["constexpr"] != {"BLOCK_M": 4, "BLOCK_N": 4, "BLOCK_K": 16, "GROUP_M": 8}
            or (kwargs["total_full_tiles_streamk"], kwargs["total_partial_tiles_streamk"],
                kwargs["iters_per_tile"]) != (3, 3, 3)):
        raise ValueError("unexpected stream-K schedule")
    opts = dict(spec["constexpr"], num_stages=3, num_warps=4)
    kernels["first_wave"][grid](**kwargs, ACC_TYPE=tl.float32, num_stages=3, num_warps=4)
    kernels["reduce_streamk"][(5,)](
        C=buffers["C"], partials=buffers["partials"], M=10, N=9, K=40,
        stride_cm=kwargs["stride_cm"], stride_cn=kwargs["stride_cn"],
        total_programs_streamk=4, total_full_tiles_streamk=3,
        total_partial_tiles_streamk=3, iters_per_tile=3, **opts)
    kernels["full_tiles"][(4,)](
        A=buffers["A"], B=buffers["B"], C=buffers["C"], M=10, N=9, K=40,
        stride_am=kwargs["stride_am"], stride_ak=kwargs["stride_ak"],
        stride_bk=kwargs["stride_bk"], stride_bn=kwargs["stride_bn"],
        stride_cm=kwargs["stride_cm"], stride_cn=kwargs["stride_cn"],
        total_tiles_streamk=5, ACC_TYPE=tl.float32, **opts)
    return True


def run(inputs, outputs, launch):
    import torch
    from gpurun.run import to_torch, TORCH_NAMES
    from interp import tensorfile

    key = launch["spec"]
    spec, path, names, data = binding(key)
    ports = spec["input_classes"][0]["inputs"]
    fixed = launch["initial"]
    record = BINDINGS[key]
    if set(fixed) != set(record["fixed"]):
        raise ValueError("initial buffer set differs from the reviewed binding")
    if set(inputs) & set(fixed) or set(inputs) | set(fixed) != set(ports):
        raise ValueError("input ports differ from the specialization")
    buffers = dict(inputs)
    for name, digest in fixed.items():
        buffers[name] = to_torch(tensorfile.read(ROOT / ports[name]["file"], digest))
    for name, desc in ports.items():
        if (list(buffers[name].shape) != desc["shape"] or not buffers[name].is_contiguous()
                or buffers[name].dtype != getattr(torch, TORCH_NAMES[desc["dtype"]])):
            raise ValueError("input layout differs from the specialization")
    if set(outputs) != {d["name"] for d in spec["output_buffers"]}:
        raise ValueError("incorrect output ports")
    for desc in spec["output_buffers"]:
        name = desc["name"]
        dtype = "uint8" if desc["dtype"] == "bool" else desc["dtype"]
        if (list(outputs[name].shape) != desc["shape"] or not outputs[name].is_contiguous()
                or outputs[name].dtype != getattr(torch, TORCH_NAMES[dtype])):
            raise ValueError("output layout differs from the specialization")
        if name in buffers:
            outputs[name].copy_(buffers[name])
        # Preserve the bool pointer ABI. The byte shadow carries a third,
        # unwritten state that a Boolean tensor file cannot represent.
        buffers[name] = outputs[name].view(torch.bool) if desc["dtype"] == "bool" else outputs[name]
    grid = tuple(spec["grid"])
    kernels = load(path, data, names)
    kwargs = arguments(key, spec, buffers, launch)
    if phase(key, spec, buffers, kernels, grid, kwargs):
        return
    if not extra(key, spec, buffers, kernels, grid, kwargs):
        name, = names
        kernels[name][grid](**kwargs)
