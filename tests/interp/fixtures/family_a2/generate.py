"""Generate A2 launch specs and tensor fixtures from independent CPU formulas."""

import argparse
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.interp.tensorfile import Tensor


def matrix_reduction():
    width = 4
    # Padding is greater than the true result, so reading it changes the maxima.
    rows = [[-8, -3, -7, -4, 90, 91], [9, -11, 4, 2, 92, 93]]
    row_stride = len(rows[0])
    values = [value for row in rows for value in row]
    maxima = [max(row[:width]) for row in rows]
    source = HERE / "matrix_reduction-input.tensor"
    result = HERE / "matrix_reduction-output.tensor"
    spec = {
        "version": 1,
        "kernel": {
            "name": "matrix_reduction",
            "lean": "VeriTile.Bench.TritonBenchG.MatrixReduction.TypedSource.originalForKernel",
            "source": "bench/tritonbench_g/matrix_reduction/matrix_reduction.py::load_reduce_kernel",
        },
        "grid": [1],
        "launch": {"carrier": "binary64"},
        "constexpr": {"BLOCK_M": len(rows), "BLOCK_N": width},
        "arguments": [
            {"parameter": "x_ptr", "buffer": "x_ptr"},
            {"parameter": "y_ptr", "buffer": "y_ptr"},
            {"parameter": "stride_xm", "value": row_stride},
            {"parameter": "stride_xn", "value": 1},
            {"parameter": "stride_y", "value": 1},
        ],
        "input_classes": [{
            "class": "boundary",
            "inputs": {"x_ptr": {"dtype": "fp32", "shape": [len(rows), row_stride],
                                 "file": source.relative_to(ROOT).as_posix()}},
            "expected": {"y_ptr": result.relative_to(ROOT).as_posix()},
        }],
        "output_buffers": [{"name": "y_ptr", "dtype": "fp32", "shape": [len(rows)]}],
    }
    return {
        source: Tensor("fp32", (len(rows), row_stride),
                       struct.pack(f"<{len(values)}f", *values)).to_bytes(),
        result: Tensor("fp32", (len(rows),),
                       struct.pack(f"<{len(maxima)}f", *maxima)).to_bytes(),
        ROOT / "experiments/interp_gpu/specs/A2/matrix_reduction.json":
            (json.dumps(spec, indent=2) + "\n").encode(),
    }


def softmax_triton(variant):
    task = f"softmax_triton{variant}" if variant else "triton_softmax"
    namespace = f"SoftmaxTriton{variant}" if variant else "TritonSoftmax"
    rows = [[-3, -2, -1], [100, 100, 100]]
    width = len(rows[0])
    shape = [len(rows), width]
    source = HERE / f"{task}-input.tensor"
    result = HERE / f"{task}-output.tensor"
    values = [value for row in rows for value in row]
    expected = []
    for row in rows:
        exponentials = [math.exp(value - max(row)) for value in row]
        total = sum(exponentials)
        expected.extend(value / total for value in exponentials)
    spec = {
        "version": 1,
        "kernel": {
            "name": task,
            "lean": f"VeriTile.Bench.Repairs.{namespace}.softmax_kernel",
            "source": f"bench/tritonbench_g/{task}/{task}.py::softmax_kernel",
        },
        "grid": [len(rows)],
        "launch": {"carrier": "binary64"},
        "constexpr": {"BLOCK_SIZE": 4},
        "arguments": [
            {"parameter": "output_ptr", "buffer": "output_ptr"},
            {"parameter": "input_ptr", "buffer": "input_ptr"},
            {"parameter": "input_row_stride", "value": width},
            {"parameter": "input_col_stride", "value": 1},
            {"parameter": "output_row_stride", "value": width},
            {"parameter": "output_col_stride", "value": 1},
            {"parameter": "n_cols", "value": width},
        ],
        "input_classes": [{
            "class": "boundary",
            "inputs": {"input_ptr": {"dtype": "fp32", "shape": shape,
                                     "file": source.relative_to(ROOT).as_posix()}},
            "expected": {"output_ptr": result.relative_to(ROOT).as_posix()},
        }],
        "output_buffers": [{"name": "output_ptr", "dtype": "fp32", "shape": shape}],
    }
    return {
        source: Tensor("fp32", tuple(shape), struct.pack(f"<{len(values)}f", *values)).to_bytes(),
        result: Tensor("fp32", tuple(shape), struct.pack(f"<{len(expected)}f", *expected)).to_bytes(),
        ROOT / f"experiments/interp_gpu/specs/A2/{task}.json":
            (json.dumps(spec, indent=2) + "\n").encode(),
    }


def softmax(row):
    numerators = [math.exp(value - max(row)) for value in row]
    total = sum(numerators)
    return [value / total for value in numerators]


def bf16_bits(value):
    # The A2 BF16 fixtures contain finite normal values and signed zeros.
    sign = int(math.copysign(1, value) < 0) << 15
    if not value:
        return sign
    mantissa, exponent = math.frexp(abs(value))
    assert -125 <= exponent <= 128
    return sign | (((exponent + 125) << 7) + round(mantissa * 256))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def case(task, function, declaration, grid, constants, args, inputs, outputs,
         carrier="binary64", extra_classes=None, source_task=None):
    def files_for(ports, role, prefix=""):
        descriptors = {}
        for port, (dtype, shape, values) in ports.items():
            path = HERE / f"{task}-{prefix}{role}-{port}.tensor"
            if dtype == "bf16":
                payload = struct.pack(f"<{len(values)}H", *(bf16_bits(value) for value in values))
            else:
                code = {"fp32": "f", "fp64": "d", "int32": "i", "int64": "q"}[dtype]
                payload = struct.pack(f"<{len(values)}{code}", *values)
            files[path] = Tensor(dtype, tuple(shape), payload).to_bytes()
            descriptors[port] = {"dtype": dtype, "shape": shape,
                                 "file": path.relative_to(ROOT).as_posix()}
        return descriptors

    files = {}
    input_desc = files_for(inputs, "in")
    output_desc = files_for(outputs, "out")
    input_classes = [{
        "class": "boundary",
        "inputs": input_desc,
        "expected": {name: desc["file"] for name, desc in output_desc.items()},
    }]
    for class_name, class_inputs, class_outputs in extra_classes or ():
        extra_in = files_for(class_inputs, "in", f"{class_name}-")
        extra_out = files_for(class_outputs, "out", f"{class_name}-")
        input_classes.append({
            "class": class_name,
            "inputs": extra_in,
            "expected": {name: desc["file"] for name, desc in extra_out.items()},
        })
    source_dir = source_task or task
    spec = {
        "version": 1,
        "kernel": {
            "name": task,
            "lean": f"VeriTile.Bench.{declaration}",
            "source": f"bench/tritonbench_g/{source_dir}/{source_dir}.py::{function}",
        },
        "grid": grid,
        "launch": {"carrier": carrier},
        "constexpr": constants,
        "arguments": [
            {"parameter": arg, "buffer": arg} if isinstance(arg, str)
            else {"parameter": arg[0], "value": arg[1]}
            for arg in args
        ],
        "input_classes": input_classes,
        "output_buffers": [
            {"name": name, "dtype": desc["dtype"], "shape": desc["shape"]}
            for name, desc in output_desc.items()
        ],
    }
    files[ROOT / f"experiments/interp_gpu/specs/A2/{task}.json"] = (
        json.dumps(spec, indent=2) + "\n").encode()
    return files


def flatten(rows):
    return [value for row in rows for value in row]


def fp32(shape, values):
    return ("fp32", shape, values)


def masked_softmax():
    rows = [[-3, -2, -1], [100, 100, 100]]
    mask = [[0, -2, 1], [1, -1, 0]]
    values = [[x + bias for x, bias in zip(row, shifts)] for row, shifts in zip(rows, mask)]
    return case("softmax_triton3", "softmax_kernel",
                "Repairs.SoftmaxTriton3.softmax_kernel", [2], {"BLOCK_SIZE": 4},
                ["output_ptr", "input_ptr", ("row_stride", 3), ("n_cols", 3), "mask_ptr"],
                {"input_ptr": fp32([2, 3], flatten(rows)), "mask_ptr": fp32([2, 3], flatten(mask))},
                {"output_ptr": fp32([2, 3], flatten(map(softmax, values)))})


def log_softmax():
    # The two k columns have different distributions. Reduce along N.
    batches = [[[-3, 12], [-2, 11], [-1, 10]],
               [[9, -7], [9, -7], [9, -4]],
               [[0, 2], [-2, 5], [3, -2]]]
    result = []
    for matrix in batches:
        def log_row(column):
            shift = max(column)
            lse = math.log(sum(math.exp(x - shift) for x in column))
            return [x - shift - lse for x in column]
        result.extend(flatten(zip(*map(log_row, zip(*matrix)))))
    return case("log_softmax", "log_softmax_kernel_repaired",
                "Repairs.LogSoftmax.Source.forwardKernel", [2, 2], {"BLOCK_M": 2, "BLOCK_N": 4},
                ["output_ptr", "input_ptr", ("M", 3), ("N", 3), ("K", 2)],
                {"input_ptr": fp32([3, 3, 2], flatten(flatten(batches)))},
                {"output_ptr": fp32([3, 3, 2], result)})


def logsumexp():
    rows = [[-3, -2, -1], [100, 100, 100]]
    result = [max(row) + math.log(sum(math.exp(x - max(row)) for x in row)) for row in rows]
    return case("logsumexp_fwd", "logsumexp_fwd_kernel",
                "Repairs.LogsumexpFwd.rowBlockKernel", [2, 1], {"D": 3, "B": 4, "HAS_SCALE": 0},
                ["x", "z", ("scale", 0)], {"x": fp32([2, 3], flatten(rows))},
                {"z": fp32([2, 1], result)})


def mean_reduction():
    rows = [[-4, -3, -2, -1, 0], [6, 6, 6, 6, 1], [1, 3, -2, 5, 2]]
    return case("mean_reduction", "mean_dim_kernel", "Repairs.MeanReduction.sourceKernel",
                [2], {"BLOCK_M": 2, "BLOCK_N": 4}, ["X", "Mean", ("M", 3), ("N", 5)],
                {"X": fp32([3, 5], flatten(rows))},
                {"Mean": fp32([3], [sum(row) / len(row) for row in rows])})


def ksoftmax():
    rows = [[-3, -2, -1], [10, 10, 10], [1, -2, 4], [2, 4, 1]]
    mask = [[1, 0, -1], [2, -1, 0]]
    probs = [softmax([x + bias for x, bias in zip(row, mask[i % 2])])
             for i, row in enumerate(rows)]
    # The registry binds numeric MASK_TYPE=1 to the source constexpr "qk".
    return case("ksoftmax_triton", "_softmax", "Repairs.Ksoftmax.forwardKernel",
                [2, 2], {"LOG": 0, "MASK_TYPE": 1, "CAUSAL": 0, "DEPTH": 4, "IS_FP16": 0},
                ["Y", "X", "M", ("stride_ym", 6), ("stride_yn", 3), ("stride_xm", 6),
                 ("stride_xn", 3), ("stride_m", 3), ("K", 3)],
                {"X": fp32([2, 2, 3], flatten(rows)), "M": fp32([2, 3], flatten(mask))},
                {"Y": fp32([2, 2, 3], flatten(probs))})


def token_softmax(model):
    scores = [[2, -2, -3, -2, -1], [10, 10, 7, 8, 6]]
    probs = [softmax(head[:2]) + softmax(head[2:]) for head in scores]
    return case(f"token_softmax_{model}", "_fwd_kernel_token_softmax",
                "Repairs.TokenSoftmaxLlama.Strided.sourceKernel", [2, 2], {"BLOCK_SIZE": 4},
                ["Logics", "B_Start_Loc", "B_Seqlen", "Prob_Out", ("stride_start", 1),
                 ("stride_length", 1), ("stride_logic_h", 5), ("stride_logic_bs", 1),
                 ("stride_prob_h", 5), ("stride_prob_bs", 1)],
                {"Logics": fp32([2, 5], flatten(scores)), "B_Start_Loc": ("int32", [2], [0, 2]),
                 "B_Seqlen": ("int32", [2], [2, 3])}, {"Prob_Out": fp32([2, 5], flatten(probs))})


def l2_forward(inputs, outputs):
    rows = [[1, 1, 1], [-2, 2, 0]]
    result = [[x / math.sqrt(sum(v * v for v in row) + 1) for x in row] for row in rows]
    return bind_values(inputs, [flatten(rows)]), bind_values(outputs, [flatten(result)])


def l2_backward(inputs, outputs):
    x = [[1, -1, 1], [-2, 2, 0]]
    dy = [[3, -1, 2], [1, 2, -1]]
    result = []
    for row, grad in zip(x, dy):
        var = sum(v * v for v in row) + 1
        inv = 1 / math.sqrt(var)
        dot = sum(g * v for v, g in zip(row, grad))
        result.extend(g * inv - dot * (1 / var) * inv * v for v, g in zip(row, grad))
    return bind_values(inputs, [flatten(x), flatten(dy)]), bind_values(outputs, [result])


def rms_rows(inputs, outputs):
    shape = next(iter(inputs.values()))[1]
    width = shape[-1]
    rows = ([[3, 0, 0], [1, -2, 2]] if width == 3 else
            [[1, -2, 3, 0, 1], [-3, 1, -1, -2, 0], [0, 0, 0, 0, 0], [0, 3, -2, 1, -1]])
    rows = rows[:math.prod(shape[:-1])]
    weights = [2, -3, 0.5, -1, 4][:width]
    inverse = [1 / math.sqrt(sum(v * v for v in row) / width + 1) for row in rows]
    result = [[(float(x) * r) * w for x, w in zip(row, weights)] for row, r in zip(rows, inverse)]
    return bind_values(inputs, [flatten(rows), weights]), bind_values(outputs, [flatten(result), inverse])


def bind_values(ports, values):
    return {name: (dtype, shape, data)
            for (name, (dtype, shape)), data in zip(ports.items(), values)}

def l2_norm_triton1():
    return case("l2_norm_triton1", "_l2_norm_fwd_1pass_kernel_repaired", "Repairs.L2NormTriton1.templateKernel",
                [2], {"BLOCK_N":4},
                ["X","Y",["N",3],["eps",1]],
                *l2_forward({"X":["fp32",[2,3]]}, {"Y":["fp32",[2,3]]}))


def l2_norm_triton2():
    return case("l2_norm_triton2", "_l2_norm_fwd_1pass_kernel_repaired", "Repairs.L2NormTriton1.templateKernel",
                [2], {"BLOCK_N":4},
                ["X","Y",["N",3],["eps",1]],
                *l2_forward({"X":["fp32",[2,3]]}, {"Y":["fp32",[2,3]]}))


def l2_norm_bwd():
    return case("l2_norm_bwd", "_l2_norm_bwd_kernel_repaired", "Repairs.L2NormBwd.sourceKernel",
                [2], {"BLOCK_N":4},
                ["X","DY","DX",["stride_x_row",3],["stride_x_col",1],["stride_dy_row",3],["stride_dy_col",1],["stride_dx_row",3],["stride_dx_col",1],["N",3],["eps",1]],
                *l2_backward({"X":["fp32",[2,3]],"DY":["fp32",[2,3]]}, {"DX":["fp32",[2,3]]}))


def rms_norm_triton():
    return case("rms_norm_triton", "rms_norm_kernel", "TritonBenchG.RmsNormTriton.rawKernel",
                [2], {"BLOCK_SIZE":4},
                ["Y","X","W",["y_stride_r",3],["y_stride_c",1],["x_stride_r",3],["x_stride_c",1],["N",3],["eps",1]],
                *rms_rows({"X":["fp32",[2,3]],"W":["fp32",[3]]}, {"Y":["fp32",[2,3]]}))


def rmsnorm_fused():
    return case("rmsnorm_fused", "rms_norm_fwd_fused", "Repairs.RmsnormFused.sourceKernel",
                [2], {"BLOCK_SIZE":4},
                ["X","Y","W",["stride",5],["N",5],["eps",1]],
                *rms_rows({"X":["fp32",[2,5]],"W":["fp32",[5]]}, {"Y":["fp32",[2,5]]}))


def rmsnorm_fused_llama():
    return case("rmsnorm_fused_llama", "_rms_norm_fwd_fused", "Repairs.RmsnormFusedLlama.runtimeKernel",
                [2], {"BLOCK_SIZE":4},
                ["X","Y","W",["stride",5],["N",5],["eps",1]],
                *rms_rows({"X":["fp32",[2,5]],"W":["fp32",[5]]}, {"Y":["fp32",[2,5]]}))


def rms_implementation_fp32_class():
    # Exact FP32 inputs whose per-operation FP32 rounding (including lane
    # absorption in var += xf*xf and tl.sum(var) plus FP32 division/sqrt/mul)
    # diverges from binary64 arithmetic.
    rows = [
        [4096.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 2.0, 3.0, 5.0, 7.0],
        [8192.0, 1.5, 1.5, 1.5, 1.5],
        [-3.0, 7.0, -11.0, 13.0, -17.0],
    ]
    weights = [f32(1 / 3), f32(-3 / 7), f32(5 / 11), f32(-7 / 13), f32(11 / 17)]
    result = []
    for row in rows:
        var = [f32(0.0)] * 4
        for lane in range(4):
            xf = f32(row[lane])
            var[lane] = f32(var[lane] + f32(xf * xf))
        xf4 = f32(row[4])
        var[0] = f32(var[0] + f32(xf4 * xf4))
        total = f32(0.0)
        for v in var:
            total = f32(total + v)
        mean = f32(total / f32(5.0))
        std = f32(math.sqrt(f32(mean + f32(1.0))))
        for x, w in zip(row, weights):
            result.append(f32(f32(f32(x) / std) * w))
    return ("normal",
            {"x_ptr": fp32([2, 2, 5], flatten(rows)), "rms_w_ptr": fp32([5], weights)},
            {"out_ptr": fp32([2, 2, 5], result)})


def rmsnorm_implementation():
    return case("rmsnorm_implementation", "rmsnorm_triton", "Repairs.RmsnormImplementation.originalForKernel",
                [2,2], {"N_SIZE":5,"eps":1,"BLOCK_N_SIZE":4},
                ["x_ptr","rms_w_ptr","out_ptr",["stride_x_batch",10],["stride_x_m",5],["stride_x_k",1],["stride_rms_w",1],["stride_out_batch",10],["stride_out_m",5],["stride_out_k",1]],
                *rms_rows({"x_ptr":["fp32",[2,2,5]],"rms_w_ptr":["fp32",[5]]}, {"out_ptr":["fp32",[2,2,5]]}),
                carrier="source-rounded",
                extra_classes=[rms_implementation_fp32_class()])



def fast_rms_layernorm():
    return case("fast_rms_layernorm", "_rms_layernorm_forward", "Repairs.FastRmsLayernorm.Kernels.regularRuntimeKernel",
                [2], {"BLOCK_SIZE":4},
                ["Y",["Y_row_stride",3],"X",["X_row_stride",3],"W",["W_row_stride",1],"r",["r_row_stride",1],["n_cols",3],["eps",1]],
                *rms_rows({"X":["fp32",[2,3]],"W":["fp32",[3]]}, {"Y":["fp32",[2,3]],"r":["fp32",[2]]}))



def layer_stats(rows, epsilon):
    means = [sum(row) / len(row) for row in rows]
    inv = [1 / math.sqrt(sum((x - mean) ** 2 for x in row) / len(row) + epsilon)
           for row, mean in zip(rows, means)]
    return means, inv


def affine_rows(rows, weights, bias, means, inv):
    return [[(x - mean) * scale * w + b for x, w, b in zip(row, weights, bias)]
            for row, mean, scale in zip(rows, means, inv)]


def layer_rows(inputs, outputs):
    x = [[-2, -1, 0, 2, 1], [4, 4, 4, 4, 4]]
    w, b = [2, -1, 0.5, 3, 1], [1, -2, 0, 0.5, 4]
    residual = [[1, 0, -3, 0, 1], [-1, 0, 4, 0, 2]]
    x1, w1, b1 = [[1, 0, -1, 2, 0], [0, -1, 1, 0, 2]], [3, 1, 2, -1, 0.5], [0, 2, 1, 0, -3]
    rowscale = [2, 1, 1, -1]
    rows = x
    values = [flatten(x), w, b]
    if "RESIDUAL" in inputs:
        values.append(flatten(residual))
        rows = [[a + b for a, b in zip(row, other)] for row, other in zip(x, residual)]
    if "X1" in inputs:
        values.extend([flatten(x1), w1, b1, rowscale])
        rows = [[a * rowscale[i] + b * rowscale[i + 2] + c
                 for a, b, c in zip(x[i], x1[i], residual[i])] for i in range(2)]
    means, inv = layer_stats(rows, 1)
    y = flatten(affine_rows(rows, w, b, means, inv))
    if "Y1" in outputs:
        result = [y, flatten(affine_rows(rows, w1, b1, means, inv)), flatten(rows), means, inv]
    elif "RESIDUAL_OUT" in outputs:
        result = [y, flatten(rows), means, inv]
    else:
        result = [y, inv, means] if "mu" in outputs else [y, means, inv]
    return bind_values(inputs, values), bind_values(outputs, result)


def head_layer_rows(inputs, outputs):
    rows = [[-2, -1, 0, 2, 1], [2, 1, 0, -1, -2], [4, 4, 4, 4, 4], [0, -3, 1, 1, 1]]
    weights = [[2, -1, 0.5, 3, 1], [1, 2, -1, 0.5, 4]]
    means, inv = layer_stats(rows, 1)
    values = [[(x - mean) * scale * w for x, w in zip(row, weights[i % 2])]
              for i, (row, mean, scale) in enumerate(zip(rows, means, inv))]
    return bind_values(inputs, [flatten(rows), flatten(weights)]), bind_values(outputs, [flatten(values)])


def welford_layer_rows(inputs, outputs):
    rows = [[-2, -1, 0, 3], [4, 3, 2, -1]]
    w, b = [2, -1, 0.5, 3], [1, -2, 0, 0.5]
    means, inv = layer_stats(rows, 1e-5)
    y = flatten(affine_rows(rows, w, b, means, inv))
    return bind_values(inputs, [flatten(rows), w, b]), bind_values(outputs, [means, inv, y])

def fast_layernorm():
    return case("fast_layernorm", "layernorm_forward", "Repairs.FastLayernorm.forwardBodyPastedKernel",
                [2], {"BLOCK_SIZE":8,"HAS_BIAS":1},
                ["Y",["Y_row_stride",5],"X",["X_row_stride",5],"W","b","r","mu",["n_cols",5],["eps",1]],
                *layer_rows({"X":["fp32",[2,5]],"W":["fp32",[5]],"b":["fp32",[5]]}, {"Y":["fp32",[2,5]],"r":["fp32",[2]],"mu":["fp32",[2]]}))


def layer_norm_triton():
    return case("layer_norm_triton", "_layer_norm_fwd_fused", "Repairs.LayerNormTriton.forwardKernel",
                [2], {"BLOCK_SIZE":4},
                ["X","Y","W","B","Mean","Rstd",["stride",5],["N",5],["eps",1]],
                *layer_rows({"X":["fp32",[2,5]],"W":["fp32",[5]],"B":["fp32",[5]]}, {"Y":["fp32",[2,5]],"Mean":["fp32",[2]],"Rstd":["fp32",[2]]}))


def layer_norm_liger():
    return case("layer_norm_liger", "_layer_norm_forward_kernel", "Repairs.LayerNormLiger.Forward.sourceKernel",
                [2], {"BLOCK_SIZE":8},
                ["Y_ptr",["Y_row_stride",5],"X_ptr",["X_row_stride",5],"W_ptr",["W_row_stride",1],"B_ptr",["B_row_stride",1],"Mean_ptr",["Mean_row_stride",1],"RSTD_ptr",["RSTD_row_stride",1],["n_cols",5],["eps",1]],
                *layer_rows({"X_ptr":["fp32",[2,5]],"W_ptr":["fp32",[5]],"B_ptr":["fp32",[5]]}, {"Y_ptr":["fp32",[2,5]],"Mean_ptr":["fp32",[2]],"RSTD_ptr":["fp32",[2]]}))


def layer_norm_ops():
    return case("layer_norm_ops", "_layer_norm_fwd_1pass_kernel", "Repairs.LayerNormOps.forwardSourcePastedKernel",
                [2], {"IS_RMS_NORM":0,"BLOCK_N":8,"HAS_RESIDUAL":1,"STORE_RESIDUAL_OUT":1,"HAS_BIAS":1},
                ["X","Y","W","B","RESIDUAL","RESIDUAL_OUT","Mean","Rstd",["stride_x_row",5],["stride_y_row",5],["stride_res_row",5],["stride_res_out_row",5],["N",5],["eps",1]],
                *layer_rows({"X":["fp32",[2,5]],"W":["fp32",[5]],"B":["fp32",[5]],"RESIDUAL":["fp32",[2,5]]}, {"Y":["fp32",[2,5]],"RESIDUAL_OUT":["fp32",[2,5]],"Mean":["fp32",[2]],"Rstd":["fp32",[2]]}))


def layer_norm_fwd():
    return case("layer_norm_fwd", "_layer_norm_fwd_1pass_kernel", "Repairs.LayerNormFwdSelectedSource.originalKernel",
                [2], {"IS_RMS_NORM":0,"BLOCK_N":8,"HAS_RESIDUAL":1,"STORE_RESIDUAL_OUT":1,"HAS_BIAS":1,"HAS_DROPOUT":0,"STORE_DROPOUT_MASK":0,"HAS_ROWSCALE":1,"HAS_X1":1,"HAS_W1":1,"HAS_B1":1},
                ["X","Y","W","B","RESIDUAL","X1","W1","B1","Y1","RESIDUAL_OUT","ROWSCALE",["SEEDS",0],["DROPOUT_MASK",0],"Mean","Rstd",["stride_x_row",5],["stride_y_row",5],["stride_res_row",5],["stride_res_out_row",5],["stride_x1_row",5],["stride_y1_row",5],["M",2],["N",5],["eps",1],["dropout_p",0]],
                *layer_rows({"X":["fp32",[2,5]],"W":["fp32",[5]],"B":["fp32",[5]],"RESIDUAL":["fp32",[2,5]],"X1":["fp32",[2,5]],"W1":["fp32",[5]],"B1":["fp32",[5]],"ROWSCALE":["fp32",[4]]}, {"Y":["fp32",[2,5]],"Y1":["fp32",[2,5]],"RESIDUAL_OUT":["fp32",[2,5]],"Mean":["fp32",[2]],"Rstd":["fp32",[2]]}))


def layernorm_fwd_triton():
    return case("layernorm_fwd_triton", "_layer_norm_fwd_kernel", "Repairs.LayernormFwdTriton.runtimeKernel",
                [2,2], {"BLOCK_SIZE":4},
                ["X","W","Y",["stride_x_N",10],["stride_x_hn",5],["stride_x_hd",1],["stride_y_N",10],["stride_y_hn",5],["stride_y_hd",1],["stride_w_hn",5],["stride_w_hd",1],["N",5],["eps",1]],
                *head_layer_rows({"X":["fp32",[2,2,5]],"W":["fp32",[2,5]]}, {"Y":["fp32",[2,2,5]]}))


def fused_layernorm_triton():
    return case("fused_layernorm_triton", "triton_red_fused_native_layer_norm_0", "Repairs.FusedLayernormTriton.Pasted.originalKernel",
                [2], {"XBLOCK":1,"RBLOCK":4},
                ["in_out_ptr0","in_ptr0","in_ptr1","in_ptr2","out_ptr0","out_ptr1",["xnumel",2],["rnumel",4]],
                *welford_layer_rows({"in_ptr0":["fp32",[2,4]],"in_ptr1":["fp32",[4]],"in_ptr2":["fp32",[4]]}, {"out_ptr0":["fp32",[2]],"in_out_ptr0":["fp32",[2]],"out_ptr1":["bf16",[2,4]]}))


def layer_norm_welfold():
    return case("layer_norm_welfold", "triton_red_fused_native_layer_norm_no_welford", "Repairs.LayerNormWelfold.SourceCode.sourceKernel",
                [2], {"XBLOCK":1,"RBLOCK":4},
                ["in_out_ptr0","in_out_ptr1","in_ptr0","in_ptr1","in_ptr2","out_ptr0",["xnumel",2],["rnumel",4]],
                *welford_layer_rows({"in_ptr0":["fp32",[2,4]],"in_ptr1":["fp32",[4]],"in_ptr2":["fp32",[4]]}, {"in_out_ptr0":["fp32",[2]],"in_out_ptr1":["fp32",[2]],"out_ptr0":["bf16",[2,4]]}))



def cross_entropy_rows(inputs, outputs):
    rows = [[-3, -2, -1], [2, 5, -3]]
    scaled = "z_loss_ptr" in outputs or "logsumexp_ptr" in outputs
    logits = [[x * (2 if scaled else 1) for x in row] for row in rows]
    lse = [max(row) + math.log(sum(math.exp(x - max(row)) for x in row)) for row in logits]
    row = logits[0]
    if "logsumexp_ptr" in outputs:
        labels, z_loss = [1, -100], 0
        loss = lse[0] - row[1]
    else:
        labels, z_loss = [3, -100], 0.125 * lse[0] * lse[0]
        loss = lse[0] - 0.25 * sum(row) / 3 - 0.75 * row[1] + z_loss
    return (bind_values(inputs, [flatten(rows), labels]),
            bind_values(outputs, [[loss, 0], lse, [z_loss, 0]]))


def kl_elements(inputs, outputs):
    x = [1, 0.5, 0.25, 0.125, 1]
    y = [0.5, 0.25, 0.25, 0.5, 2]
    result = [a * math.log(a / b) for a, b in zip(x, y)]
    return bind_values(inputs, [x, y]), bind_values(outputs, [result])


def kl_rows(inputs, outputs):
    prediction = [[-2, -1, 0, -3, -1], [0, -2, -1, -1, -4]]
    target = [[0.5, 0.25, 0, 0.125, 0.125], [1, 0.5, 0.25, 0, 0.125]]
    reduced = len(outputs["loss_ptr"][1]) == 1
    losses = [[q * (math.log(max(q, 0.25) if reduced else q) - x) if q else 0
               for x, q in zip(pred, row)] for pred, row in zip(prediction, target)]
    result = [sum(row) for row in losses] if reduced else flatten(losses)
    return bind_values(inputs, [flatten(prediction), flatten(target)]), bind_values(outputs, [result])

def cross_entropy1():
    return case("cross_entropy1", "cross_entropy_fwd_kernel", "Repairs.CrossEntropy1.forwardKernel",
                [2,1], {"BLOCK_SIZE":4,"HAS_SMOOTHING":1,"SPLIT":0},
                ["loss_ptr","lse_ptr","logits_ptr","labels_ptr",["smoothing",0.25],["lse_square_scale",0.125],["ignored_index",-100],["total_classes",3],["class_start_idx",2],["n_cols",3],["n_rows",2],["logits_row_stride",3]],
                *cross_entropy_rows({"logits_ptr":["fp32",[2,3]],"labels_ptr":["int64",[2]]}, {"loss_ptr":["fp32",[2]],"lse_ptr":["fp32",[2]]}))


def cross_entropy2():
    return case("cross_entropy2", "cross_entropy_fwd_kernel", "Repairs.CrossEntropy2.forwardKernel",
                [2,1], {"BLOCK_SIZE":4,"HAS_SMOOTHING":1,"SPLIT":0},
                ["loss_ptr","lse_ptr","z_loss_ptr","logits_ptr","labels_ptr",["smoothing",0.25],["logit_scale",2],["lse_square_scale",0.125],["ignored_index",-100],["total_classes",3],["class_start_idx",2],["n_cols",3],["n_rows",2],["logits_row_stride",3]],
                *cross_entropy_rows({"logits_ptr":["fp32",[2,3]],"labels_ptr":["int32",[2]]}, {"loss_ptr":["fp32",[2]],"lse_ptr":["fp32",[2]],"z_loss_ptr":["fp32",[2]]}))


def cross_entropy_ops():
    return case("cross_entropy_ops", "cross_entropy_fwd_kernel", "Repairs.CrossEntropyOps.forwardKernel",
                [2,1], {"BLOCK_SIZE":4,"HAS_SMOOTHING":1,"SPLIT":0},
                ["loss_ptr","lse_ptr","z_loss_ptr","logits_ptr","labels_ptr",["smoothing",0.25],["logit_scale",2],["lse_square_scale",0.125],["ignored_index",-100],["total_classes",3],["class_start_idx",2],["n_cols",3],["n_rows",2],["logits_row_stride",3]],
                *cross_entropy_rows({"logits_ptr":["fp32",[2,3]],"labels_ptr":["int64",[2]]}, {"loss_ptr":["fp32",[2]],"lse_ptr":["fp32",[2]],"z_loss_ptr":["fp32",[2]]}))


def fast_ce_loss():
    return case("fast_ce_loss", "_cross_entropy_forward", "Repairs.FastCeLoss.TypedSource.forwardKernel",
                [2], {"VOCAB_SIZE":3,"BLOCK_SIZE":4,"DO_SOFTCAPPING":0,"SOFTCAP":1,"DO_LOGIT_SCALING":1,"LOGIT_SCALE":2},
                ["logits_ptr",["logits_row_stride",3],"loss_ptr","logsumexp_ptr","labels_ptr"],
                *cross_entropy_rows({"logits_ptr":["fp32",[2,3]],"labels_ptr":["int64",[2]]}, {"loss_ptr":["fp32",[2]],"logsumexp_ptr":["fp32",[2]]}))


def kldiv_compute_fp32_class():
    # Exact FP32 inputs where FP32 rounding of x / y and log(x / y) diverges
    # strongly from binary64 arithmetic.
    x = [1000001.0, 3.0, 1025.0, 16777215.0, 5.0]
    y = [1000000.0, 11.0, 1024.0, 16777214.0, 3.0]
    result = [f32(f32(a) * f32(math.log(f32(f32(a) / f32(b))))) for a, b in zip(x, y)]
    return ("normal",
            {"x_ptr": fp32([5], x), "y_ptr": fp32([5], y)},
            {"output_ptr": fp32([5], result)})


def kldiv_compute():
    return case("kldiv_compute", "kldivergence_kernel", "Repairs.KldivCompute.KernelDSL.originalForKernel",
                [2], {"BLOCK_SIZE":4},
                ["x_ptr","y_ptr","output_ptr",["n_elements",5]],
                *kl_elements({"x_ptr":["fp32",[5]],"y_ptr":["fp32",[5]]}, {"output_ptr":["fp32",[5]]}),
                carrier="source-rounded",
                extra_classes=[kldiv_compute_fp32_class()])


def kldiv_ops():
    return case("kldiv_ops", "_kldiv_kernel_forward", "Repairs.KldivOps.forwardKernel",
                [2], {"BLOCK_SIZE":4,"log_target":0,"reduction":1},
                ["y_ptr",["y_stride",5],"gt_ptr",["gt_stride",5],"loss_ptr",["loss_stride",1],["n_cols",5],["eps",0.25]],
                *kl_rows({"y_ptr":["fp32",[2,5]],"gt_ptr":["fp32",[2,5]]}, {"loss_ptr":["fp32",[2]]}))


def kldiv_triton():
    return case("kldiv_triton", "_kldiv_kernel_forward_repaired", "Repairs.KldivTriton.forwardTemplateKernel",
                [2], {"BLOCK_SIZE":4,"log_target":0,"reduction":0},
                ["y_ptr",["y_stride",5],"gt_ptr",["gt_stride",5],"loss_ptr",["loss_stride",5],["n_cols",5]],
                *kl_rows({"y_ptr":["fp32",[2,5]],"gt_ptr":["fp32",[2,5]]}, {"loss_ptr":["fp32",[2,5]]}))



def stream_softmax(inputs, outputs):
    width = inputs["input_ptr"][1][-1]
    rows = [[-3, -2, -1, -4, 2][:width], [20, 20, 20, 20, 20][:width]]
    return bind_values(inputs, [flatten(rows)]), bind_values(outputs, [flatten(map(softmax, rows))])

def max_reduction():
    values = [-4, -2, -3, -2, -5]
    maxima = [max(values[i:i + 4]) for i in range(0, len(values), 4)]
    return case("max_reduction", "max_kernel_1", "Repairs.MaxReduction.stage1Kernel",
                [2], {"BLOCK_SIZE": 4}, ["inp", "mid", ("M", 5)],
                {"inp": fp32([5], values)}, {"mid": fp32([2], maxima)})


def max_reduction_stage2():
    # All-negative inputs with mid_size = 3 < BLOCK_MID = 4 exercise masked -inf padding;
    # placing the maximum at the last valid lane (index 2) also pins the mid_size mask boundary.
    values = [-5.5, -4.0, -2.25]
    return case("max_reduction_stage2", "max_kernel_2", "Repairs.MaxReduction.stage2Kernel",
                [1], {"BLOCK_MID": 4}, ["mid", "out", ("mid_size", 3)],
                {"mid": fp32([3], values)}, {"out": fp32([], [max(values)])},
                source_task="max_reduction")


def softmax_flaggems():
    return case("softmax_flaggems", "softmax_kernel_inner", "Repairs.SoftmaxFlaggemsFiniteSeedV2.forward_inner_kernel",
                [2], {"TILE_N":4,"ONE_TILE_PER_CTA":1},
                ["output_ptr","input_ptr",["M",2],["N",3]],
                *stream_softmax({"input_ptr":["fp32",[2,3]]}, {"output_ptr":["fp32",[2,3]]}))


def softmax_optimize():
    return case("softmax_optimize", "softmax_kernel_online_v2_repaired", "Repairs.SoftmaxOptimize.sourceKernel",
                [2], {"TILE_N":4},
                ["output_ptr","input_ptr",["M",2],["N",5]],
                *stream_softmax({"input_ptr":["fp32",[2,5]]}, {"output_ptr":["fp32",[2,5]]}))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    fixtures = (matrix_reduction() | softmax_triton(1) | softmax_triton(2)
                | softmax_triton(0) | masked_softmax() | log_softmax() | logsumexp()
                | mean_reduction() | ksoftmax() | token_softmax("llama") | token_softmax("bloom")
                | l2_norm_triton1() | l2_norm_triton2() | l2_norm_bwd()
                | rms_norm_triton() | rmsnorm_fused() | rmsnorm_fused_llama()
                | rmsnorm_implementation() | fast_rms_layernorm()
                | fast_layernorm() | layer_norm_triton() | layer_norm_liger()
                | layer_norm_ops() | layer_norm_fwd() | layernorm_fwd_triton()
                | fused_layernorm_triton() | layer_norm_welfold()
                | cross_entropy1() | cross_entropy2() | cross_entropy_ops()
                | fast_ce_loss() | kldiv_compute() | kldiv_ops()
                | kldiv_triton()
                | max_reduction() | max_reduction_stage2() | softmax_flaggems()
                | softmax_optimize())
    for path, expected in fixtures.items():
        if check:
            if not path.is_file() or path.read_bytes() != expected:
                parser.exit(1, f"stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.write_bytes(expected)


if __name__ == "__main__":
    main()
