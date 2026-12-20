"""Generate Family A1 benchmark fixtures and specs from independent scalar formulas."""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from interp.tensorfile import Tensor

DATA = HERE / "family_a1"
SPECS = ROOT / "experiments/interp_gpu/specs/A1"
ARTIFACTS = {}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_from_bits(bits):
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def sigmoid_b64(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def philox4x32_10(seed, c0, c1, c2=0, c3=0):
    s = seed & 0xFFFFFFFFFFFFFFFF
    k0 = s & 0xFFFFFFFF
    k1 = (s >> 32) & 0xFFFFFFFF
    c0 &= 0xFFFFFFFF
    c1 &= 0xFFFFFFFF
    c2 &= 0xFFFFFFFF
    c3 &= 0xFFFFFFFF
    for _ in range(10):
        hi0 = (0xCD9E8D57 * c2) >> 32
        lo0 = (0xCD9E8D57 * c2) & 0xFFFFFFFF
        hi1 = (0xD2511F53 * c0) >> 32
        lo1 = (0xD2511F53 * c0) & 0xFFFFFFFF
        c0, c1, c2, c3 = (hi0 ^ c1 ^ k0) & 0xFFFFFFFF, lo0, (hi1 ^ c3 ^ k1) & 0xFFFFFFFF, lo1
        k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
        k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c0, c1, c2, c3


def fold_sign(word):
    word &= 0xFFFFFFFF
    return word if word < (1 << 31) else (1 << 32) - 1 - word


def triton_rand_f32(seed, offset):
    c0, _, _, _ = philox4x32_10(seed, offset & 0xFFFFFFFF, 0, 0, 0)
    scale = f32_from_bits(0x2FFFFFFF)
    return f32(f32(float(fold_sign(c0))) * scale)


def artifact(path, content):
    previous = ARTIFACTS.get(path)
    if previous is not None and previous != content:
        raise ValueError(f"conflicting artifact content for {path}")
    ARTIFACTS[path] = content


def data(name, dtype, shape, values):
    if len(values) != math.prod(shape):
        raise ValueError(f"{name}: shape {shape} expects {math.prod(shape)} values, got {len(values)}")
    if dtype == "fp32":
        raw = struct.pack(f"<{len(values)}f", *(f32(v) for v in values))
    elif dtype == "fp64":
        raw = struct.pack(f"<{len(values)}d", *(float(v) for v in values))
    elif dtype == "int32":
        raw = struct.pack(f"<{len(values)}i", *(int(v) for v in values))
    elif dtype == "bool":
        raw = bytes(1 if v else 0 for v in values)
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    path = DATA / (name + ".tensor")
    encoded = Tensor(dtype, tuple(shape), raw).to_bytes()
    artifact(path, encoded)
    return {"dtype": dtype, "shape": shape, "file": str(path.relative_to(ROOT))}


def spec_doc(task, lean, py_fn, grid, carrier, constants, arguments, cases, output_buffers, source_task=None):
    src = source_task or task
    doc = {
        "version": 1,
        "kernel": {
            "name": task,
            "lean": f"VeriTile.Bench.Repairs.{lean}",
            "source": f"bench/tritonbench_g/{src}/{src}.py::{py_fn}",
        },
        "grid": list(grid),
        "launch": {"carrier": carrier},
        "constexpr": constants,
        "arguments": [
            {"parameter": a, "buffer": a} if isinstance(a, str)
            else {"parameter": a[0], "value": a[1]}
            for a in arguments
        ],
        "input_classes": [
            {
                "class": cls,
                "inputs": ins,
                "expected": {k: t["file"] for k, t in outs.items()},
            }
            for cls, ins, outs in cases
        ],
        "output_buffers": [
            {"name": k, "dtype": t["dtype"], "shape": t["shape"]}
            for k, t in output_buffers.items()
        ],
    }
    artifact(SPECS / f"{task}.json", (json.dumps(doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def build_source_rounded():
    # 1. add_example (smoke)
    x = [1.0, -2.5, 3.25, 0.0, 4.5]
    y = [0.5, 2.5, -1.25, -0.5, 1.5]
    out = [f32(f32(a) + f32(b)) for a, b in zip(x, y)]
    ins = {"in_ptr0": data("add_example-x", "fp32", [5], x),
           "in_ptr1": data("add_example-y", "fp32", [5], y)}
    outs = {"out_ptr": data("add_example-out", "fp32", [5], out)}
    spec_doc("add_example", "AddExample.Contiguous.add_kernel", "add_kernel",
             [2], "source-rounded", {},
             ["in_ptr0", "in_ptr1", "out_ptr", ("n_elements", 5), ("BLOCK_SIZE", 4)],
             [("normal", ins, outs)], outs)

    # 2. add_value (smoke)
    x = [-10.0, -1.5, 0.0, 2.25, 5.5]
    out = [f32(f32(v) + f32(10.0)) for v in x]
    ins = {"x_ptr": data("add_value-x", "fp32", [5], x)}
    outs = {"output_ptr": data("add_value-out", "fp32", [5], out)}
    spec_doc("add_value", "AddValue.Contiguous.sourceKernel", "puzzle1_kernel",
             [2], "source-rounded", {"BLOCK_SIZE": 4},
             ["x_ptr", "output_ptr", ("N", 5)],
             [("normal", ins, outs)], outs)

    # 3. cosine_compute
    x = [0.0, 0.5, -1.0, 1.5, 2.0]
    out = [f32(math.cos(f32(v))) for v in x]
    ins = {"a": data("cosine_compute-a", "fp32", [5], x)}
    outs = {"b": data("cosine_compute-b", "fp32", [5], out)}
    spec_doc("cosine_compute", "CosineCompute.sourceKernel", "cos_func",
             [2], "source-rounded", {"BLOCK_SIZE": 4},
             ["a", "b", ("n_elements", 5)],
             [("normal", ins, outs)], outs)

    # 4. dropout_triton
    x = [1.0, -2.0, 3.5, 4.0, -0.5]
    keep = [1, 0, 1, 0, 1]
    p = 0.5
    out = [f32(f32(v) / f32(f32(1.0) - f32(p))) if k != 0 else f32(0.0) for v, k in zip(x, keep)]
    ins = {"x_ptr": data("dropout_triton-x", "fp32", [5], x),
           "x_keep_ptr": data("dropout_triton-keep", "int32", [5], keep)}
    outs = {"output_ptr": data("dropout_triton-out", "fp32", [5], out)}
    spec_doc("dropout_triton", "DropoutTriton.quotedOriginalKernel", "_dropout",
             [2], "source-rounded", {"BLOCK_SIZE": 4},
             ["x_ptr", "x_keep_ptr", "output_ptr", ("n_elements", 5), ("p", p)],
             [("normal", ins, outs)], outs)

    # 5. masked_add_cuda (smoke)
    grad = [1.0, -2.0, 3.0, 4.0, -5.0]
    p_vals = [2.0, 10.0, -4.0, 8.0, 6.0]
    p_mask = [0, 1, 0, 1, 0]
    alpha = 0.5
    out = [f32(f32(g) + f32(f32(pv) * f32(alpha))) if m == 0 else f32(g)
           for g, pv, m in zip(grad, p_vals, p_mask)]
    ins = {"grad_ptr": data("masked_add_cuda-grad", "fp32", [5], grad),
           "p_ptr": data("masked_add_cuda-p", "fp32", [5], p_vals),
           "p_mask_ptr": data("masked_add_cuda-mask", "int32", [5], p_mask)}
    outs = {"grad_ptr": data("masked_add_cuda-out", "fp32", [5], out)}
    spec_doc("masked_add_cuda", "MaskedAddCuda.sourceKernel", "masked_add_kernel",
             [2], "source-rounded", {"BLOCK_SIZE": 4},
             ["grad_ptr", "p_ptr", "p_mask_ptr", ("n_elements", 5), ("alpha", alpha)],
             [("normal", ins, outs)], outs)

    # 6. relu_triton_kernel (smoke)
    x = [-3.0, -0.25, 0.0, 1.5, 4.25]
    out = [f32(v) if f32(v) >= 0.0 else f32(0.0) for v in x]
    ins = {"x_ptr": data("relu_triton_kernel-x", "fp32", [5], x)}
    outs = {"out_ptr": data("relu_triton_kernel-out", "fp32", [5], out)}
    spec_doc("relu_triton_kernel", "ReluTritonKernel.sourceKernel", "relu_kernel",
             [2], "source-rounded", {"N": 5, "block_size": 4},
             ["x_ptr", "out_ptr"],
             [("normal", ins, outs)], outs)

    # 7. sin_computation
    x = [0.0, 0.5, -1.0, 1.5, -2.0]
    out = [f32(math.sin(f32(v))) for v in x]
    ins = {"in_ptr0": data("sin_computation-x", "fp32", [5], x)}
    outs = {"out_ptr": data("sin_computation-out", "fp32", [5], out)}
    spec_doc("sin_computation", "SinComputation.Contiguous.sourceKernel", "sin_kernel",
             [2], "source-rounded", {},
             ["in_ptr0", "out_ptr", ("n_elements", 5), ("BLOCK_SIZE", 4)],
             [("normal", ins, outs)], outs)

    # 8. sin_kernel
    x = [0.0, 0.25, -0.75, 1.25, 2.5]
    out = [f32(math.sin(f32(v))) for v in x]
    ins = {"x_ptr": data("sin_kernel-x", "fp32", [5], x)}
    outs = {"output_ptr": data("sin_kernel-out", "fp32", [5], out)}
    spec_doc("sin_kernel", "SinKernel.sourceKernel", "kernel_function",
             [2], "source-rounded", {"BLOCK_SIZE": 4},
             ["x_ptr", "output_ptr", ("n_elements", 5)],
             [("normal", ins, outs)], outs)

    # 9. triton_mul2 (smoke)
    x = [-3.5, 0.0, 1.25, 4.0, -0.5]
    out = [f32(f32(2.0) * f32(v)) for v in x]
    ins = {"in_ptr0": data("triton_mul2-x", "fp32", [5], x)}
    outs = {"out_ptr": data("triton_mul2-out", "fp32", [5], out)}
    spec_doc("triton_mul2", "TritonMul2.sourceKernel", "mul2_kernel",
             [2], "source-rounded", {},
             ["in_ptr0", "out_ptr", ("n_elements", 5), ("BLOCK_SIZE", 4)],
             [("normal", ins, outs)], outs)

    # 10. vector_addition (smoke)
    x = [1.0, -2.0, 3.5, 0.25, -4.5]
    y = [0.5, 2.0, -1.5, 0.75, 1.5]
    out = [f32(f32(a) + f32(b)) for a, b in zip(x, y)]
    ins = {"x_ptr": data("vector_addition-x", "fp32", [5], x),
           "y_ptr": data("vector_addition-y", "fp32", [5], y)}
    outs = {"output_ptr": data("vector_addition-out", "fp32", [5], out)}
    spec_doc("vector_addition", "VectorAddition.Contiguous.add_kernel", "add_kernel",
             [2], "source-rounded", {"BLOCK_SIZE": 4},
             ["x_ptr", "y_ptr", "output_ptr", ("n_elements", 5)],
             [("normal", ins, outs)], outs)

    # 11. vector_addition_custom (smoke)
    a = [2.0, -1.5, 0.5, 3.0, -0.25]
    b = [1.0, 1.5, -2.5, 0.25, 4.25]
    out = [f32(f32(x) + f32(y)) for x, y in zip(a, b)]
    ins = {"A": data("vector_addition_custom-a", "fp32", [5], a),
           "B": data("vector_addition_custom-b", "fp32", [5], b)}
    outs = {"C": data("vector_addition_custom-c", "fp32", [5], out)}
    spec_doc("vector_addition_custom", "VectorAdditionCustom.Contiguous.add_kernel", "_add_kernel",
             [2], "source-rounded", {"BLOCK": 4},
             ["A", "B", "C", ("size", 5)],
             [("normal", ins, outs)], outs)


def build_binary64():
    # 12. apply_penalty
    logits = [[2.0, -1.0, 4.0, 0.5], [-2.0, 3.0, 1.5, -0.5]]
    pres = [0.25, 0.5]
    freq = [0.5, 0.25]
    rep = [2.0, 0.5]
    tids = [0, 2, 1, 3]
    tcnt = [2, 1, 3, 2]
    csum = [0, 2, 4]
    out_logits = [row[:] for row in logits]
    for b in range(2):
        for idx in range(csum[b], csum[b + 1]):
            tok = tids[idx]
            cnt = tcnt[idx]
            cur = float(f32(logits[b][tok]))
            r = cur / rep[b] if cur > 0.0 else cur * rep[b]
            fl = r - cnt * freq[b]
            pl = fl - pres[b]
            out_logits[b][tok] = f32(pl)
    ins = {
        "Logits": data("apply_penalty-logits", "fp32", [2, 4], [v for r in logits for v in r]),
        "presence_penalty": data("apply_penalty-pres", "fp32", [2], pres),
        "freqency_penalty": data("apply_penalty-freq", "fp32", [2], freq),
        "repetition_penalty": data("apply_penalty-rep", "fp32", [2], rep),
        "p_token_ids": data("apply_penalty-tids", "int32", [4], tids),
        "p_token_counts": data("apply_penalty-tcnt", "int32", [4], tcnt),
        "p_cumsum_seq_len": data("apply_penalty-csum", "int32", [3], csum),
    }
    outs = {"Logits": data("apply_penalty-out", "fp32", [2, 4], [v for r in out_logits for v in r])}
    spec_doc("apply_penalty", "ApplyPenalty.sourceKernel", "_fwd_kernel_apply_penalty_repaired",
             [2], "binary64", {"BLOCK_P": 4},
             ["Logits", "presence_penalty", "freqency_penalty", "repetition_penalty",
              "p_token_ids", "p_token_counts", "p_cumsum_seq_len",
              ("stride_logit_b", 4), ("stride_logit_s", 1)],
             [("normal", ins, outs)], outs)

    # 13. fifth_order_sph_harmonics
    coords = [(0.5, -0.25, 0.75), (-0.5, 1.0, 0.25), (0.0, 0.5, -0.5)]
    c000 = 1.73430461568895
    c001 = 2.32681380862329
    c002 = 1.60565407233314
    c003 = 3.21130814466628
    c004 = 3.31662479035540
    c005 = 6.21867148191637
    c006 = 6.21867148191637
    c007 = 1.60565407233314
    c009 = 11.6340690431164
    c010 = 12.8452325786651
    c011 = 12.4373429638327
    c012 = 12.8452325786651
    c013 = 13.8744369255116
    c017 = 33.9852909359329
    c018 = 7.35803132638072
    c020 = -44.1481879582843
    c021 = -41.6233107765348
    c022 = -29.4321253055229
    c023 = -23.2681380862329
    c024 = -19.2678488679977
    c025 = -19.2678488679977
    c026 = -16.9926454679664
    c027 = -16.9926454679664
    c028 = -13.8744369255116
    c029 = -16.5831239517770
    c030 = 3.46860923137790
    c031 = -8.49632273398321
    c032 = -5.20291384706685
    c033 = -3.46860923137790
    c034 = -1.73430461568895
    sph_out = []
    for x, y, z in coords:
        v05 = x * x * x * x * x
        v06 = x * x * x * x
        v07 = x * x * x
        v08 = x * x
        v14 = y * y * y * y * y
        v15 = y * y * y * y
        v16 = y * y * y
        v17 = y * y
        v23 = z * z * z * z * z
        v24 = z * z * z * z
        v25 = z * z * z
        v26 = z * z
        ys = [
            c001 * v05 + c009 * v24 * x + c023 * v07 * v26,
            y * (c022 * v07 * z - c022 * v25 * x),
            c000 * v05 + v07 * (c028 * v17 + c033 * v26) + x * (-c021 * v17 * v26 + c032 * v24),
            c027 * v07 * y * z + x * (c017 * v16 * z + c026 * v25 * y),
            c002 * v05 + v07 * (c003 * v26 + c025 * v17) + x * (c002 * v24 + c010 * v15 + c024 * v17 * v26),
            c004 * v14 + v16 * (c029 * v08 + c029 * v26) + y * (c005 * v06 + c006 * v24 + c011 * v08 * v26),
            c002 * v23 + v25 * (c003 * v08 + c024 * v17) + z * (c007 * v06 + c012 * v15 + c024 * v08 * v17),
            v16 * (c026 * v08 - c026 * v26) + y * (-c031 * v06 + c031 * v24),
            c034 * v23 + v25 * (c013 * v17 + c030 * v08) + z * (c021 * v08 * v17 - c032 * v06),
            y * (c018 * v06 + c018 * v24 + c020 * v08 * v26),
            c001 * v23 + c009 * v06 * z + c023 * v08 * v25,
        ]
        sph_out.extend(f32(v) for v in ys)
    ins = {"coord_ptr": data("fifth_order_sph_harmonics-coord", "fp32", [3, 3],
                             [c for row in coords for c in row])}
    outs = {"output_ptr": data("fifth_order_sph_harmonics-out", "fp32", [3, 11], sph_out)}
    spec_doc("fifth_order_sph_harmonics", "FifthOrderSphHarmonics.forwardPastedKernel",
             "fifth_order_fwd_repaired", [2], "binary64",
             {"block_size": 2, "coord_numel": 9, "output_numel": 33, "col_offset": 0, "output_stride": 11},
             ["coord_ptr", "output_ptr"],
             [("normal", ins, outs)], outs)

    # 14. fused_activation
    x = [0.5, -1.0, 1.5, 0.0, -0.5]
    bias = [0.25, -0.5]
    inp = [1.0, 2.0, -1.0, 0.5, 3.0]
    mult = 0.5
    out = [f32(sigmoid_b64(mult * inp[i] + x[i] + bias[i % len(bias)])) for i in range(len(x))]
    ins = {"x_ptr": data("fused_activation-x", "fp32", [5], x),
           "bias_ptr": data("fused_activation-bias", "fp32", [2], bias),
           "in_ptr": data("fused_activation-in", "fp32", [5], inp)}
    outs = {"x_ptr": data("fused_activation-out", "fp32", [5], out)}
    spec_doc("fused_activation", "FusedActivation.sourceKernel", "fused_add_mul_activation_kernel",
             [2], "binary64",
             {"num_weights": 2, "xnumel": 5, "multiplier": mult, "activation": "sigmoid", "BLOCK_SIZE": 4},
             ["x_ptr", "bias_ptr", "in_ptr"],
             [("normal", ins, outs)], outs)

    # 15. geglu_tanh_triton
    # Triton 3.7.1 materializes this assigned Python literal as an FP32
    # tensor before the binary64 carrier evaluates the expression.
    s2p = f32(0.7978845608028654)
    a = [-1.5, -0.5, 0.0, 0.5, 1.5]
    b = [2.0, -1.0, 3.0, 0.5, -2.0]
    out = []
    for av, bv in zip(a, b):
        ac = av * av * av
        targ = s2p * (av + 0.044715 * ac)
        ga = 0.5 * av * (1.0 + math.tanh(targ))
        out.append(f32(ga * bv))
    ins = {"a": data("geglu_tanh_triton-a", "fp32", [5], a),
           "b": data("geglu_tanh_triton-b", "fp32", [5], b)}
    outs = {"c": data("geglu_tanh_triton-c", "fp32", [5], out)}
    spec_doc("geglu_tanh_triton", "GegluTanhTriton.forwardKernel", "_geglu_tanh_forward_kernel_repaired",
             [2], "binary64", {"n_elements": 5, "BLOCK_SIZE": 4},
             ["a", "b", "c"],
             [("normal", ins, outs)], outs)

    # 16. isfinite_kernel (normal + special with inf/-inf/nan)
    x_norm = [-2.0, 0.0, 1.5, -0.25, 3.0]
    out_norm = [math.isfinite(v) for v in x_norm]
    x_spec = [float("inf"), float("-inf"), float("nan"), -0.0, 1.0]
    out_spec = [math.isfinite(v) for v in x_spec]
    ins_n = {"in0_ptr": data("isfinite_kernel-x", "fp32", [5], x_norm)}
    outs_n = {"out0_ptr": data("isfinite_kernel-out", "bool", [5], out_norm)}
    ins_s = {"in0_ptr": data("isfinite_kernel-special-x", "fp32", [5], x_spec)}
    outs_s = {"out0_ptr": data("isfinite_kernel-special-out", "bool", [5], out_spec)}
    spec_doc("isfinite_kernel", "IsfiniteKernel.sourceKernel", "isfinite_strided_chunk",
             [2], "binary64", {"BLOCK_SIZE": 4},
             ["in0_ptr", "out0_ptr", ("in0_stride", 1), ("out0_stride", 1), ("n", 5)],
             [("normal", ins_n, outs_n), ("special", ins_s, outs_s)], outs_n)

    # 17. pow_scalar_tensor
    val0 = 2.0
    exps = [-1.0, 0.0, 0.5, 2.0, 3.0]
    out = [f32(val0 ** e) for e in exps]
    ins = {"in0_ptr": data("pow_scalar_tensor-x", "fp32", [5], exps)}
    outs = {"out0_ptr": data("pow_scalar_tensor-out", "fp32", [5], out)}
    spec_doc("pow_scalar_tensor", "PowScalarTensor.Checked.originalKernel",
             "pow_func_scalar_tensor_kernel_rank_1", [2], "binary64",
             {"in0_stride_order0": 0, "out0_stride_order0": 0, "tile_size0": 4, "one_tile_per_cta": True},
             [("val0", val0), "in0_ptr", "out0_ptr", ("in0_stride0", 1), ("out0_stride0", 1),
              ("s0", 5), ("num_tasks", 2), ("tiles_per_cta", 1)],
             [("normal", ins, outs)], outs)

    # 18. relu_strided_buffer (smoke)
    x = [-2.5, -0.5, 0.0, 1.25, 3.5]
    out = [f32(v if v > 0.0 else 0.0) for v in x]
    ins = {"in0_ptr": data("relu_strided_buffer-x", "fp32", [5], x)}
    outs = {"out0_ptr": data("relu_strided_buffer-out", "fp32", [5], out)}
    spec_doc("relu_strided_buffer", "ReluStridedBuffer.originalKernel",
             "relu_forward_kernel_rank_1", [2], "binary64",
             {"in0_stride_order0": 0, "out0_stride_order0": 0, "tile_size0": 4, "one_tile_per_cta": True},
             ["in0_ptr", "out0_ptr", ("in0_stride0", 1), ("out0_stride0", 1),
              ("s0", 5), ("num_tasks", 2), ("tiles_per_cta", 1)],
             [("normal", ins, outs)], outs)

    # 19. seeded_dropout
    x = [1.0, -2.0, 3.0, 4.0, -5.0]
    p = 0.5
    seed = 42
    out = [f32(x[i] / (1.0 - p)) if triton_rand_f32(seed, i) > p else f32(0.0) for i in range(len(x))]
    ins = {"x_ptr": data("seeded_dropout-x", "fp32", [5], x)}
    outs = {"output_ptr": data("seeded_dropout-out", "fp32", [5], out)}
    spec_doc("seeded_dropout", "SeededDropout.runtimeKernel", "_seeded_dropout",
             [2], "binary64", {"BLOCK_SIZE": 4},
             ["x_ptr", "output_ptr", ("n_elements", 5), ("p", p), ("seed", seed)],
             [("normal", ins, outs)], outs)

    # 20. square_matrix (smoke)
    rows = [[-2.0, 0.5, 3.0], [1.5, -0.25, 4.0]]
    out = [f32(v * v) for r in rows for v in r]
    ins = {"input_ptr": data("square_matrix-in", "fp32", [2, 3], [v for r in rows for v in r])}
    outs = {"output_ptr": data("square_matrix-out", "fp32", [2, 3], out)}
    spec_doc("square_matrix", "SquareMatrix.fp32Kernel", "square_kernel",
             [2], "binary64", {"BLOCK_SIZE": 4},
             ["output_ptr", "input_ptr", ("input_row_stride", 3), ("output_row_stride", 3), ("n_cols", 3)],
             [("normal", ins, outs)], outs)

    # 21. swiglu_backward
    x = [-1.0, 0.0, 1.0, 0.5, -0.5, 2.0]
    y = [2.0, -1.0, 0.5, 1.5, -2.0, 0.25]
    dout = [0.5, 1.0, -1.5, 2.0, 0.25, -0.5]
    out_v, dx_v, dy_v = [], [], []
    for xv, yv, dv in zip(x, y, dout):
        xs = sigmoid_b64(xv)
        dx_v.append(f32(xs * (1.0 + xv * (1.0 - xs)) * yv * dv))
        dy_v.append(f32(xv * xs * dv))
        out_v.append(f32(xv * xs * yv))
    ins = {"X": data("swiglu_backward-x", "fp32", [2, 3], x),
           "Y": data("swiglu_backward-y", "fp32", [2, 3], y),
           "DOUT": data("swiglu_backward-dout", "fp32", [2, 3], dout)}
    outs = {"OUT": data("swiglu_backward-out", "fp32", [2, 3], out_v),
            "DX": data("swiglu_backward-dx", "fp32", [2, 3], dx_v),
            "DY": data("swiglu_backward-dy", "fp32", [2, 3], dy_v)}
    spec_doc("swiglu_backward", "SwigluBackward.sourceKernel", "_swiglu_bwd_kernel",
             [2, 2], "binary64", {"BLOCK_N": 2, "RECOMPUTE_OUTPUT": True},
             ["X", "Y", "DOUT", "OUT", "DX", "DY",
              ("stride_x_row", 3), ("stride_y_row", 3), ("stride_dout_row", 3),
              ("stride_out_row", 3), ("stride_dx_row", 3), ("stride_dy_row", 3), ("ncols", 3)],
             [("normal", ins, outs)], outs)

    # 22. swiglu_fwd
    x = [-1.0, 0.0, 1.0, 0.5, -0.5, 2.0]
    y = [2.0, -1.0, 0.5, 1.5, -2.0, 0.25]
    out = [f32(xv * sigmoid_b64(xv) * yv) for xv, yv in zip(x, y)]
    ins = {"X": data("swiglu_fwd-x", "fp32", [2, 3], x),
           "Y": data("swiglu_fwd-y", "fp32", [2, 3], y)}
    outs = {"OUT": data("swiglu_fwd-out", "fp32", [2, 3], out)}
    spec_doc("swiglu_fwd", "SwigluFwd.sourceKernel", "_swiglu_fwd_kernel",
             [2, 2], "binary64", {"BLOCK_N": 2},
             ["X", "Y", "OUT", ("stride_x_row", 3), ("stride_y_row", 3), ("stride_out_row", 3), ("ncols", 3)],
             [("normal", ins, outs)], outs)

    # 23. swiglu_triton
    a = [-1.0, 0.0, 1.5, 0.5, -0.5, 2.0]
    b = [1.5, -2.0, 0.5, 2.0, -1.0, 0.25]
    out = [f32((av * sigmoid_b64(av)) * bv) for av, bv in zip(a, b)]
    ins = {"a_ptr": data("swiglu_triton-a", "fp32", [2, 3], a),
           "b_ptr": data("swiglu_triton-b", "fp32", [2, 3], b)}
    outs = {"c_ptr": data("swiglu_triton-c", "fp32", [2, 3], out)}
    spec_doc("swiglu_triton", "SwigluTriton.forwardKernel", "_swiglu_forward_kernel",
             [2], "binary64", {"n_cols": 3, "BLOCK_SIZE": 4},
             ["a_ptr", "b_ptr", "c_ptr", ("stride", 3)],
             [("normal", ins, outs)], outs)

    # 24. uniform_sampling
    n = 10
    block = 4
    seed = 42
    offset = 0
    lo, hi = 0.0, 1.0
    out = [0.0] * n
    scale_f32 = f32_from_bits(0x2FFFFFFF)
    for pid in range((n + 4 * block - 1) // (4 * block)):
        for lane in range(block):
            i4 = pid * block + lane
            c0 = ((offset & 0xFFFFFFFF) + i4) & 0xFFFFFFFF
            c1 = (offset >> 32) & 0xFFFFFFFF
            r = philox4x32_10(seed, c0, c1, 0, 0)
            for k in range(4):
                off_k = pid * block * 4 + lane + k * block
                if off_k < n:
                    u = float(f32(f32(float(fold_sign(r[k]))) * scale_f32))
                    out[off_k] = f32(u * (hi - lo) + lo)
    outs = {"out_ptr": data("uniform_sampling-out", "fp32", [n], out)}
    spec_doc("uniform_sampling", "UniformSampling.runtimeKernel", "uniform_sampling_repaired_kernel",
             [1], "binary64", {"BLOCK": block},
             ["out_ptr", ("N", n), ("philox_seed", seed), ("philox_offset", offset),
              ("from_", lo), ("to", hi)],
             [("normal", {}, outs)], outs)


def build_secondary_a1():
    # 25. fifth_order_sph_harmonics_bwd (#900)
    coords = [(0.5, -0.25, 0.75), (-0.5, 1.0, 0.25), (0.0, 0.5, -0.5)]
    init_grad = [(0.25, -0.5, 0.125), (0.0, 0.5, -0.25), (1.0, -0.25, 0.5)]
    sph_grads = [
        [0.5, -0.25, 1.0, 0.25, -0.5, 0.75, -0.125, 0.5, -0.75, 0.25, 1.0],
        [-0.5, 0.25, -0.5, 1.0, 0.125, -0.25, 0.5, -1.0, 0.25, -0.5, 0.75],
        [0.25, 0.5, -0.25, 0.5, 1.0, -0.5, 0.25, 0.125, -0.5, 0.75, -0.25],
    ]
    c000 = 1.60565407233314
    c001 = 3.00000000000000
    c002 = 3.21130814466628
    c003 = 1.60565407233314
    c004 = 6.42261628933256
    c005 = 6.42261628933256
    c008 = 6.93721846275580
    c009 = 11.6340690431164
    c010 = 12.8452325786651
    c011 = 6.21867148191637
    c012 = 6.21867148191637
    c014 = 12.4373429638327
    c017 = 12.8452325786651
    c018 = 13.8744369255116
    c021 = 27.7488738510232
    c027 = 7.35803132638072
    c036 = -8.67152307844475
    c037 = 3.46860923137790
    c038 = -88.2963759165686
    c039 = -83.2466215530696
    c044 = -44.1481879582843
    c045 = -41.6233107765348
    c046 = -38.5356977359954
    c047 = -38.5356977359954
    c048 = -33.1662479035540
    c049 = -33.9852909359329
    c052 = -29.4321253055229
    c053 = -27.7488738510232
    c054 = -20.8116553882674
    c055 = -19.2678488679977
    c056 = -19.2678488679977
    c057 = -16.9926454679664
    c058 = -16.9926454679664
    c059 = -13.8744369255116
    c060 = -16.5831239517770
    c061 = -8.49632273398321
    c062 = -6.93721846275580
    c063 = -5.20291384706685
    c064 = -3.46860923137790
    e000 = 11.63406904311645
    e001 = -69.8044142586987
    e002 = -88.2963759165687
    e003 = 46.5362761724656
    e004 = -46.5362761724658
    e005 = 8.67152307844475
    e006 = -50.9779364038992
    e007 = 8.0282703616657
    e008 = 24.87468592766548
    e009 = 24.8746859276654
    e010 = -33.9852909359328
    e011 = -33.98529093593284
    e012 = 29.43212530552288
    e013 = 101.9558728077987
    e014 = 51.3809303146604
    e015 = 51.3809303146604
    e016 = 46.5362761724656
    e017 = -46.5362761724658
    e018 = -88.2963759165687
    e019 = 11.63406904311645
    e020 = -69.8044142586987
    e021 = -50.9779364038992
    e022 = 6.42261628933256
    e023 = 24.8746859276654
    e024 = 24.87468592766548
    e025 = 8.0282703616657
    e026 = -33.9852909359328
    e027 = -33.98529093593284
    e028 = 29.43212530552288
    out_grad = []
    for (x, y, z), (gx0, gy0, gz0), gs in zip(coords, init_grad, sph_grads):
        g_0, g_1, g_2, g_3, g_4, g_5, g_6, g_7, g_8, g_9, g_10 = gs
        v06 = x * x * x * x
        v07 = x * x * x
        v08 = x * x
        v15 = y * y * y * y
        v16 = y * y * y
        v17 = y * y
        v24 = z * z * z * z
        v25 = z * z * z
        v26 = z * z
        gx = gx0 + (
            g_0 * (e000 * v06 + c009 * v24 + e001 * v08 * v26)
            + g_1 * y * (e002 * v08 * z - c052 * v25)
            + g_10 * (e003 * v07 * z + e004 * v25 * x)
            + g_2 * (c001 * v08 * (c059 * v17 + c064 * v26) + e005 * v06 - c045 * v17 * v26 + c063 * v24)
            + g_3 * (e006 * v08 * y * z - c049 * v16 * z + c057 * v25 * y)
            + g_4 * (c000 * v24 + c001 * v08 * (c002 * v26 + c055 * v17) + e007 * v06 + c010 * v15 + c056 * v17 * v26)
            + g_5 * (c048 * v16 * x + y * (e008 * v07 + e009 * v26 * x))
            + g_6 * (c005 * v25 * x + z * (c004 * v07 + c046 * v17 * x))
            + g_7 * (e010 * v16 * x - e011 * v07 * y)
            + g_8 * (c008 * v25 * x + z * (c039 * v17 * x - c054 * v07))
            + g_9 * y * (e012 * v07 + c038 * v26 * x)
        )
        gy = gy0 + (
            g_1 * (c052 * v07 * z - c052 * v25 * x)
            + g_2 * (-c039 * v26 * x * y + c053 * v07 * y)
            + g_3 * (c058 * v07 * z + x * (e013 * v17 * z + c057 * v25))
            + g_4 * (c047 * v07 * y + x * (e014 * v16 + c046 * v26 * y))
            + g_5 * (c001 * v17 * (c060 * v08 + c060 * v26) + c011 * v06 + c012 * v24 + c014 * v08 * v26 - c060 * v15)
            + g_6 * (c046 * v25 * y + z * (e015 * v16 + c046 * v08 * y))
            + g_7 * (c001 * v17 * (c057 * v08 - c057 * v26) - c061 * v06 + c061 * v24)
            + g_8 * (c021 * v25 * y + c039 * v08 * y * z)
            + g_9 * (c027 * v06 + c027 * v24 + c044 * v08 * v26)
        )
        gz = gz0 + (
            g_0 * (e016 * v25 * x + e017 * v07 * z)
            + g_1 * y * (-e018 * v26 * x + c052 * v07)
            + g_10 * (c009 * v06 + e019 * v24 + e020 * v08 * v26)
            + g_2 * (c062 * v07 * z + x * (-c039 * v17 * z + c054 * v25))
            + g_3 * (c058 * v07 * y + x * (e021 * v26 * y - c049 * v16))
            + g_4 * (c005 * v07 * z + x * (c046 * v17 * z + e022 * v25))
            + g_5 * (c048 * v16 * z + y * (e023 * v08 * z + e024 * v25))
            + g_6 * (c001 * v26 * (c002 * v08 + c056 * v17) + c003 * v06 + e025 * v24 + c017 * v15 + c056 * v08 * v17)
            + g_7 * (-e026 * v16 * z + e027 * v25 * y)
            + g_8 * (c001 * v26 * (c018 * v17 + c037 * v08) + c036 * v24 + c045 * v08 * v17 - c063 * v06)
            + g_9 * y * (e028 * v25 + c038 * v08 * z)
        )
        out_grad.extend((f32(gx), f32(gy), f32(gz)))
    ins = {
        "coord_ptr": data("fifth_order_sph_harmonics_bwd-coord", "fp32", [3, 3],
                          [c for row in coords for c in row]),
        "coord_grad_ptr": data("fifth_order_sph_harmonics_bwd-cgrad-in", "fp32", [3, 3],
                               [c for row in init_grad for c in row]),
        "sph_grad_ptr": data("fifth_order_sph_harmonics_bwd-sgrad", "fp32", [3, 11],
                             [c for row in sph_grads for c in row]),
    }
    outs = {"coord_grad_ptr": data("fifth_order_sph_harmonics_bwd-cgrad-out", "fp32", [3, 3], out_grad)}
    spec_doc("fifth_order_sph_harmonics_bwd", "FifthOrderSphHarmonics.backwardPastedKernel",
             "fifth_order_bwd_repaired", [2], "binary64",
             {"block_size": 2, "coord_numel": 9, "output_numel": 33, "col_offset": 0, "output_stride": 11},
             ["coord_ptr", "coord_grad_ptr", "sph_grad_ptr",
              ("upstream_row_stride", 11), ("upstream_col_stride", 1)],
             [("normal", ins, outs)], outs, source_task="fifth_order_sph_harmonics")

    # 26. geglu_tanh_triton_bwd (#900)
    # The backward kernel materializes the same FP32 literal as case 15.
    s2p = f32(0.7978845608028654)
    dc = [0.5, -1.0, 2.0, 0.25, -0.5]
    a = [-1.5, -0.5, 0.0, 0.5, 1.5]
    b = [2.0, -1.0, 3.0, 0.5, -2.0]
    da_out, db_out = [], []
    for dcv, av, bv in zip(dc, a, b):
        ac = av * av * av
        targ = s2p * (av + 0.044715 * ac)
        tr = math.tanh(targ)
        ga = 0.5 * av * (1.0 + tr)
        db = dcv * ga
        t1 = 0.5 * (1.0 + tr)
        tsq = tr * tr
        t2 = 0.5 * av * (1.0 - tsq) * (s2p * (1.0 + 3.0 * 0.044715 * av * av))
        da = dcv * bv * (t1 + t2)
        da_out.append(f32(da))
        db_out.append(f32(db))
    ins = {"dc": data("geglu_tanh_triton_bwd-dc", "fp32", [5], dc),
           "a": data("geglu_tanh_triton_bwd-a-in", "fp32", [5], a),
           "b": data("geglu_tanh_triton_bwd-b-in", "fp32", [5], b)}
    outs = {"a": data("geglu_tanh_triton_bwd-a-out", "fp32", [5], da_out),
            "b": data("geglu_tanh_triton_bwd-b-out", "fp32", [5], db_out)}
    spec_doc("geglu_tanh_triton_bwd", "GegluTanhTriton.backwardKernel",
             "_geglu_tanh_backward_kernel_repaired", [2], "binary64",
             {"n_elements": 5, "BLOCK_SIZE": 4},
             ["dc", "a", "b"],
             [("normal", ins, outs)], outs, source_task="geglu_tanh_triton")

    # 27. swiglu_triton_bwd (#900)
    dc = [0.5, -1.0, 1.5, -0.5, 2.0, 0.25]
    a = [-1.0, 0.0, 1.5, 0.5, -0.5, 2.0]
    b = [1.5, -2.0, 0.5, 2.0, -1.0, 0.25]
    da_out, db_out = [], []
    for dcv, av, bv in zip(dc, a, b):
        sig = sigmoid_b64(av)
        silu = av * sig
        db = dcv * silu
        da = dcv * (silu * (1.0 - sig) + sig) * bv
        da_out.append(f32(da))
        db_out.append(f32(db))
    ins = {"dc_ptr": data("swiglu_triton_bwd-dc", "fp32", [2, 3], dc),
           "a_ptr": data("swiglu_triton_bwd-a-in", "fp32", [2, 3], a),
           "b_ptr": data("swiglu_triton_bwd-b-in", "fp32", [2, 3], b)}
    outs = {"a_ptr": data("swiglu_triton_bwd-a-out", "fp32", [2, 3], da_out),
            "b_ptr": data("swiglu_triton_bwd-b-out", "fp32", [2, 3], db_out)}
    spec_doc("swiglu_triton_bwd", "SwigluTriton.backwardKernel", "_swiglu_backward_kernel",
             [2], "binary64", {"n_cols": 3, "BLOCK_SIZE": 4},
             ["dc_ptr", "a_ptr", "b_ptr", ("stride", 3)],
             [("normal", ins, outs)], outs, source_task="swiglu_triton")

    # 28. triton_mul2_inplace (#900)
    x = [-3.5, 0.0, 1.25, 4.0, -0.5]
    out = [f32(f32(2.0) * f32(v)) for v in x]
    ins = {"ptr": data("triton_mul2_inplace-in", "fp32", [5], x)}
    outs = {"ptr": data("triton_mul2_inplace-out", "fp32", [5], out)}
    spec_doc("triton_mul2_inplace", "TritonMul2.inplaceSourceKernel", "mul2_inplace_kernel",
             [2], "source-rounded", {},
             ["ptr", ("n_elements", 5), ("BLOCK_SIZE", 4)],
             [("normal", ins, outs)], outs, source_task="triton_mul2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify committed fixtures and specs match generated bytes")
    args = parser.parse_args()
    build_source_rounded()
    build_binary64()
    build_secondary_a1()

    if args.check:
        expected_files = set(ARTIFACTS.keys())
        actual_files = set(DATA.glob("*.tensor")) | set(SPECS.glob("*.json"))
        stale = sorted(actual_files - expected_files)
        if stale:
            raise SystemExit(f"stale generated files: {[str(p.relative_to(ROOT)) for p in stale]}")
        for path, content in sorted(ARTIFACTS.items()):
            if not path.is_file() or path.read_bytes() != content:
                raise SystemExit(f"out-of-date artifact: {path.relative_to(ROOT)}")
        print(f"OK: {len(ARTIFACTS)} Family A1 fixtures and specs match independent generator")
    else:
        DATA.mkdir(parents=True, exist_ok=True)
        SPECS.mkdir(parents=True, exist_ok=True)
        for path, content in sorted(ARTIFACTS.items()):
            path.write_bytes(content)
        print(f"Wrote {len(ARTIFACTS)} Family A1 fixtures and specs")


if __name__ == "__main__":
    main()
